#ifndef MITHRIL_RS32_PRO1_CONTRACTIONS_CUH
#define MITHRIL_RS32_PRO1_CONTRACTIONS_CUH

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include "rs32_prover_host.cuh"

/* ============================================================================
 * Mithril Pro 1 Mathematical Contractions (CPU Reference in Audit-Hardened RS32)
 *
 * Implements all four Pro 1 mathematical reformulations inside the current
 * RS32 narrow-leaf architecture (MITHRIL-RS32-V1, 768 B leaves, independent
 * bitwise-GF128 verifier) with toggleable flags so each improvement can be
 * isolated, differentially verified bit-for-bit against baseline Choice III,
 * and timed independently:
 *
 *   A. Direct-W correction (eliminates R6 P6 endpoint-product contraction)
 *   B. Cube-table dual-channel contraction (kappa = 0xbc) + d=3 / d=4 ternary-
 *      face early cell-axis panels (with and without singleton W)
 *   C. Native GF(2^256) recursive Karatsuba binary Gram contraction (81 x u16
 *      forms, anti-diagonal XOR reduction, 127 bins across R6..R12)
 *   D. Fused Stage 4 O1/O2 schedule (D0/D2 moments during O1 -> first WSC
 *      message s0/s1/s2 -> immediate in-register endpoint folding into
 *      half-length T'/E', skipping full T/E materialization)
 * ============================================================================ */

#define PRO1_KAPPA   ((uint8_t)0xBCu) /* kappa^2 + kappa + 1 = 0 in GF(2^8)/0x11b */
#define PRO1_KAPPA2  ((uint8_t)0xBDu) /* kappa^2 = kappa + 1 = 0xBD */

typedef struct {
    int use_direct_w;      /* 1: compute W_l_proj directly from 64 vertices (skip R6 P6) */
    int panel_d;           /* 0: native Choice III; 3: 3-axis (216 faces); 4: 4-axis (324 faces) */
    int use_native_gram;   /* 1: compute R6..R12 127 bins via 81x16-bit binary Gram matrices */
    int use_fused_stage4;  /* 1: derive WSC round-0 s0/s1/s2 in O1, materialize only half T'/E' */
} pro1_opts_t;

typedef struct {
    double ms_stage3a_r0_r5;
    double ms_stage3a_r6_r12;
    double ms_stage4_o1_o2_wsc;
    double ms_total;
    uint64_t r6_r12_var_muls;
    uint64_t r6_r12_pub_muls;
} pro1_timing_t;

/* ==================== 1. CUBE TABLE (256 B) & LINEAR MAP L(a,b) ==================== */
typedef struct {
    uint8_t  cube[256];      /* x^3 in GF(2^8)/0x11b */
    uint8_t  mul_k[256];     /* kappa * x */
    uint8_t  mul_k2[256];    /* kappa^2 * x */
    uint8_t  sr[256];        /* x^128 = sqrt(x) */
    bf128_t  L_lo[256];      /* L(a, 0) = iota(kappa*a) + theta*iota(sr(kappa^2*a)) */
    bf128_t  L_hi[256];      /* L(0, b) = iota(kappa^2*b) + theta*iota(sr(kappa*b)) */
    /* Competitive control: dual-output nibble LUT (2 x 16 x 256 x 2B = 16 KiB) */
    uint16_t nib_lo[16][256]; /* packs T(lo_nib(x), y) | (S(lo_nib(x), y) << 8) */
    uint16_t nib_hi[16][256]; /* packs T(hi_nib(x), y) | (S(hi_nib(x), y) << 8) */
} pro1_cube_tables_t;

static inline bf128_t pro1_iota8(uint8_t v) {
    bf128_t acc = bf128_zero();
    for (int b = 0; b < 8; b++) if ((v >> b) & 1u) acc = bf128_add(acc, MITHRIL_IOTA16_BASIS[b]);
    return acc;
}

static inline void pro1_cube_tables_init(pro1_cube_tables_t *ct) {
    bf128_t theta = MITHRIL_IOTA16_BASIS[8];
    for (int i = 0; i < 256; i++) {
        uint8_t x = (uint8_t)i;
        uint8_t x2 = bf8_mul(x, x);
        ct->cube[i]   = bf8_mul(x2, x);
        ct->mul_k[i]  = bf8_mul(PRO1_KAPPA, x);
        ct->mul_k2[i] = bf8_mul(PRO1_KAPPA2, x);
        uint8_t s = x; for (int k = 0; k < 7; k++) s = bf8_mul(s, s);
        ct->sr[i] = s;
    }
    for (int i = 0; i < 256; i++) {
        uint8_t a = (uint8_t)i;
        /* L(a, 0) = iota(kappa*a) + theta * iota(sr(kappa^2*a)) */
        ct->L_lo[i] = bf128_add(pro1_iota8(ct->mul_k[a]),
                                bf128_mul_karatsuba(theta, pro1_iota8(ct->sr[ct->mul_k2[a]])));
        /* L(0, b) = iota(kappa^2*b) + theta * iota(sr(kappa*b)) */
        ct->L_hi[i] = bf128_add(pro1_iota8(ct->mul_k2[a]),
                                bf128_mul_karatsuba(theta, pro1_iota8(ct->sr[ct->mul_k[a]])));
    }
    /* Dual-output nibble LUT control: T = x*y^2, S = x^2*y (both linear in x!) */
    for (int n = 0; n < 16; n++) {
        uint8_t xl = (uint8_t)n, xh = (uint8_t)(n << 4);
        uint8_t xl2 = bf8_mul(xl, xl), xh2 = bf8_mul(xh, xh);
        for (int yi = 0; yi < 256; yi++) {
            uint8_t y = (uint8_t)yi, y2 = bf8_mul(y, y);
            uint8_t Tl = bf8_mul(xl, y2), Sl = bf8_mul(xl2, y);
            uint8_t Th = bf8_mul(xh, y2), Sh = bf8_mul(xh2, y);
            ct->nib_lo[n][yi] = (uint16_t)Tl | ((uint16_t)Sl << 8);
            ct->nib_hi[n][yi] = (uint16_t)Th | ((uint16_t)Sh << 8);
        }
    }
}

/* Pack (d0, d1, d2) into 24 bits of u32 for a single cell (x, y) */
static inline uint32_t pro1_pack_d(const pro1_cube_tables_t *ct, uint8_t x, uint8_t y) {
    uint8_t d0 = x ^ y;
    uint8_t d1 = x ^ ct->mul_k[y];
    uint8_t d2 = d1 ^ y;
    return (uint32_t)d0 | ((uint32_t)d1 << 8) | ((uint32_t)d2 << 16);
}

/* Nonvertex face symbol (a | b<<8) from packed XORed d_word: 3 cube lookups + 2 XORs */
static inline uint16_t pro1_face_ab(const pro1_cube_tables_t *ct, uint32_t dword) {
    uint8_t c0 = ct->cube[dword & 0xFFu];
    uint8_t c1 = ct->cube[(dword >> 8) & 0xFFu];
    uint8_t c2 = ct->cube[(dword >> 16) & 0xFFu];
    return (uint16_t)(c1 ^ c0) | ((uint16_t)(c2 ^ c0) << 8);
}

/* Singleton W symbol (a | b<<8) from packed d_word: NO cubing! */
static inline uint16_t pro1_singleton_ab(const pro1_cube_tables_t *ct, uint32_t dword) {
    uint8_t d1 = (uint8_t)((dword >> 8) & 0xFFu);
    uint8_t d2 = (uint8_t)((dword >> 16) & 0xFFu);
    uint8_t a  = ct->mul_k2[d2];
    uint8_t b  = ct->mul_k[d1];
    return (uint16_t)a | ((uint16_t)b << 8);
}

static inline bf128_t pro1_apply_L(const pro1_cube_tables_t *ct, uint16_t ab) {
    return bf128_add(ct->L_lo[ab & 0xFFu], ct->L_hi[ab >> 8]);
}

/* ==================== 2. NATIVE GF(2^256) RECURSIVE KARATSUBA GRAM ==================== */
/* Splits 128-bit operand into 27 x u16 forms (3^3 = 27) via 64->32->16 Karatsuba */
static inline void pro1_kara128_to_27_u16(bf128_t x, uint16_t out[27]) {
    uint64_t l64 = (uint64_t)x.w[0] | ((uint64_t)x.w[1] << 32);
    uint64_t h64 = (uint64_t)x.w[2] | ((uint64_t)x.w[3] << 32);
    uint64_t c64[3] = { l64, h64, l64 ^ h64 };
    int idx = 0;
    for (int i = 0; i < 3; i++) {
        uint32_t l32 = (uint32_t)(c64[i] & 0xFFFFFFFFULL);
        uint32_t h32 = (uint32_t)(c64[i] >> 32);
        uint32_t c32[3] = { l32, h32, l32 ^ h32 };
        for (int j = 0; j < 3; j++) {
            uint16_t l16 = (uint16_t)(c32[j] & 0xFFFFu);
            uint16_t h16 = (uint16_t)(c32[j] >> 16);
            out[idx++] = l16;
            out[idx++] = h16;
            out[idx++] = (uint16_t)(l16 ^ h16);
        }
    }
}

/* Splits 256-bit E operand into 81 x u16 forms (3^4 = 81): [0..26]=a0, [27..53]=a1, [54..80]=a0^a1 */
static inline void pro1_kara256_to_81_u16(bf256_t a, uint16_t out[81]) {
    pro1_kara128_to_27_u16(a.lo, out);
    pro1_kara128_to_27_u16(a.hi, out + 27);
    for (int i = 0; i < 27; i++) out[54 + i] = (uint16_t)(out[i] ^ out[27 + i]);
}

/* Recombine 27 x 31-bit leaf polynomials -> reduced GF(2^128) element */
static inline bf128_t pro1_recombine_27_to_bf128(const uint32_t leaf[27]) {
    uint64_t p64[3][2]; /* each 127-bit poly stored in 2 x u64 */
    for (int i = 0; i < 3; i++) {
        uint64_t p32[3]; /* each 63-bit poly stored in u64 */
        for (int j = 0; j < 3; j++) {
            uint32_t L = leaf[i * 9 + j * 3 + 0];
            uint32_t H = leaf[i * 9 + j * 3 + 1];
            uint32_t M = leaf[i * 9 + j * 3 + 2];
            uint32_t mid = M ^ L ^ H;
            p32[j] = (uint64_t)L ^ ((uint64_t)mid << 16) ^ ((uint64_t)H << 32);
        }
        uint64_t L = p32[0], H = p32[1], mid = p32[2] ^ L ^ H;
        p64[i][0] = L ^ (mid << 32);
        p64[i][1] = H ^ (mid >> 32);
    }
    /* Recombine 3 x 127-bit polys -> 255-bit poly in r[4] x u64 */
    uint64_t L0 = p64[0][0], L1 = p64[0][1];
    uint64_t H0 = p64[1][0], H1 = p64[1][1];
    uint64_t M0 = p64[2][0] ^ L0 ^ H0, M1 = p64[2][1] ^ L1 ^ H1;
    uint64_t r0 = L0;
    uint64_t r1 = L1 ^ M0;
    uint64_t r2 = M1 ^ H0;
    uint64_t r3 = H1;
    /* Reduce 255-bit poly modulo t^128 + t^7 + t^2 + t + 1 (identical to bf128_reduce256) */
    r2 ^= (r3 >> 57) ^ (r3 >> 62) ^ (r3 >> 63);
    r1 ^= (r3 << 7) ^ (r3 << 2) ^ (r3 << 1) ^ r3;
    r1 ^= (r2 >> 57) ^ (r2 >> 62) ^ (r2 >> 63);
    r0 ^= (r2 << 7) ^ (r2 << 2) ^ (r2 << 1) ^ r2;
    bf128_t res;
    res.w[0] = (uint32_t)r0;
    res.w[1] = (uint32_t)(r0 >> 32);
    res.w[2] = (uint32_t)r1;
    res.w[3] = (uint32_t)(r1 >> 32);
    return res;
}

/* Sum_i (A_i * B_i) in GF(2^256) via 81 x (16x16 binary Gram matrix + anti-diagonal XOR) */
static inline bf256_t pro1_gram_dot_bf256(
    const bf256_t *A, const bf256_t *B, size_t n_streams, bf128_t tau
) {
    /* 81 leaves x 16 rows x 16-bit column parity bitmask (GF(2) Gram matrix PQ) */
    uint16_t G_mat[81][16];
    memset(G_mat, 0, sizeof(G_mat));
    for (size_t i = 0; i < n_streams; i++) {
        uint16_t fa[81], fb[81];
        pro1_kara256_to_81_u16(A[i], fa);
        pro1_kara256_to_81_u16(B[i], fb);
        for (int leaf = 0; leaf < 81; leaf++) {
            uint16_t x = fa[leaf], y = fb[leaf];
            if ((x & y) == 0u && (x == 0u || y == 0u)) continue;
            for (int p = 0; p < 16; p++) {
                if ((x >> p) & 1u) G_mat[leaf][p] ^= y;
            }
        }
    }
    /* Anti-diagonal XOR reduction: raw(t) = sum_{p,q<16} G[p,q] * t^(p+q) */
    uint32_t leaf_poly[81];
    for (int leaf = 0; leaf < 81; leaf++) {
        uint32_t acc = 0u;
        for (int p = 0; p < 16; p++) acc ^= ((uint32_t)G_mat[leaf][p]) << p;
        leaf_poly[leaf] = acc;
    }
    /* Linear Karatsuba + GF(2^128) + GF(2^256) reconstruction ONCE per bin! */
    bf128_t L = pro1_recombine_27_to_bf128(leaf_poly);
    bf128_t H = pro1_recombine_27_to_bf128(leaf_poly + 27);
    bf128_t M = pro1_recombine_27_to_bf128(leaf_poly + 54);
    bf256_t res;
    res.lo = bf128_add(L, bf128_mul_karatsuba(H, tau));
    res.hi = bf128_add(M, L);
    return res;
}

/* ==================== 3. COMPLETE RS32 PROVER WITH PRO 1 CONTRACTIONS ==================== */
static inline double pro1_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* Runs complete RS32 prover with selectable Pro 1 options (Direct-W, Cube Panel d=3/4,
 * Native Gram R6..R12, Fused Stage 4 O1/O2) and emits the exact MITHRIL-RS32-V1 wire proof. */
static size_t rs32_host_prove_pro1(
    const uint8_t *inputs,
    uint32_t log_n,
    int rs_mode,
    mithril_witness_mode_t wit_mode,
    int n_queries,
    int pow_bits,
    const pro1_opts_t *opts,
    cuda_host_proof_trace_t *tr,
    pro1_timing_t *tm,
    uint8_t *wire_out, size_t wire_cap
) {
    double t_start = pro1_now_ms();
    if (tm) memset(tm, 0, sizeof(*tm));

    const uint32_t n_hashes  = 1u << log_n;
    const uint32_t log_k     = log_n + 1u;
    const uint32_t log_rs    = log_n + 3u;
    const uint32_t n_k       = 1u << log_k;
    const uint32_t n_rs      = 1u << log_rs;
    const uint32_t n_leaves0 = n_rs >> 1;
    const uint32_t log_hh    = log_n - 7u;
    const uint32_t n_hh      = 1u << log_hh;
    const int log_zc         = 6 + 7 + (int)log_hh;
    const int log_outer      = 11 + (int)log_hh;
    const uint32_t n_outer   = 1u << log_outer;

    int n_fri_trees = 2, fri_arity[3] = {8, 8, 1}, r_stop = 7;
    uint32_t k_final = 128u;
    if (log_n == 14u)      { n_fri_trees = 2; fri_arity[0]=8; fri_arity[1]=4; fri_arity[2]=1; r_stop=6;  k_final=512u; }
    else if (log_n == 16u) { n_fri_trees = 3; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=2; r_stop=8;  k_final=512u; }
    else if (log_n == 18u) { n_fri_trees = 3; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=8; r_stop=10; k_final=512u; }

    int fri_commit_round[4], fri_tree_depth[4];
    uint32_t fri_tree_leaves[4];
    {
        int r_cur = 1;
        for (int t = 0; t < n_fri_trees; t++) {
            int la = (fri_arity[t] == 8) ? 3 : (fri_arity[t] == 4) ? 2 : 1;
            fri_commit_round[t] = r_cur;
            fri_tree_depth[t]   = (int)log_rs - r_cur - la;
            fri_tree_leaves[t]  = 1u << fri_tree_depth[t];
            r_cur += la;
        }
    }

    memset(tr, 0, sizeof(*tr));
    tr->hdr.n_hashes       = n_hashes;
    tr->hdr.log_interleave = 3u;
    tr->hdr.log_k          = log_k;
    tr->hdr.log_rs         = log_rs;
    tr->hdr.n_queries      = (uint32_t)n_queries;
    tr->hdr.pow_bits       = (uint32_t)pow_bits;
    tr->hdr.wl_mode        = 0u;
    tr->hdr.rs_mode        = (uint32_t)rs_mode;
    tr->hdr.n_fri_trees    = (uint32_t)n_fri_trees;
    tr->hdr.fri_arity[0]   = (uint32_t)fri_arity[0];
    tr->hdr.fri_arity[1]   = (uint32_t)fri_arity[1];
    tr->hdr.fri_arity[2]   = (uint32_t)fri_arity[2];
    tr->hdr.k_final        = k_final;

    rs32_tables_t T;
    if (!rs32_tables_init(&T, log_k, log_rs)) return 0;
    bf128_t tau = bf128_find_tau();

    /* ==================== STAGE 1 & STAGE 2 (IDENTICAL TO BASELINE) ==================== */
    uint64_t *polys[3];
    for (int m = 0; m < 3; m++) polys[m] = (uint64_t *)calloc((size_t)n_outer * 2u, sizeof(uint64_t));
    uint8_t *X_dense = NULL, *Y_dense = NULL;
    if (wit_mode == MITHRIL_WIT_DENSE_XY) {
        X_dense = (uint8_t *)malloc((size_t)n_hashes * 640u);
        Y_dense = (uint8_t *)malloc((size_t)n_hashes * 640u);
    }
    for (uint32_t H = 0; H < n_hh; H++) {
        for (uint32_t l = 0; l < 128u; l++) {
            uint32_t h = (H << 7) | l;
            uint8_t Xloc[10][64], Yloc[10][64], M_out[64];
            mithril_grostl_mmo_witness(inputs + (size_t)h * 64u, Xloc, Yloc, M_out);
            if (wit_mode == MITHRIL_WIT_DENSE_XY) {
                memcpy(X_dense + (size_t)h * 640u, Xloc, 640u);
                memcpy(Y_dense + (size_t)h * 640u, Yloc, 640u);
            }
            const uint8_t *st_ptr[12];
            st_ptr[0] = inputs + (size_t)h * 64u;
            for (int r = 0; r < 10; r++) st_ptr[1 + r] = Yloc[r];
            st_ptr[11] = M_out;
            uint64_t bit_mask = 1ULL << (l & 63u);
            uint32_t word_idx = l >> 6;
            for (int m = 0; m < 3; m++) {
                for (int st = 0; st < 4; st++) {
                    const uint8_t *sp = st_ptr[m * 4 + st];
                    for (int c = 0; c < 64; c++) {
                        uint8_t val = sp[c];
                        for (int b = 0; b < 8; b++) if ((val >> b) & 1u) {
                            uint32_t v = (H << 11) | ((uint32_t)st << 9) | ((uint32_t)c << 3) | (uint32_t)b;
                            polys[m][(size_t)v * 2u + word_idx] |= bit_mask;
                        }
                    }
                }
            }
        }
    }

    uint8_t (*tree0)[32] = (uint8_t (*)[32])malloc((size_t)(2u * n_leaves0) * 32u);
    uint8_t *leaves0 = (uint8_t *)malloc((size_t)n_leaves0 * 768u);
    {
        uint8_t *src_lo0[3], *src_lo1[3], *src_hi0[3], *src_hi1[3];
        uint8_t *all_lo0[3], *all_lo1[3], *all_hi0[3], *all_hi1[3];
        for (int p = 0; p < 3; p++) {
            src_lo0[p] = (uint8_t *)malloc((size_t)n_k * 32u); src_lo1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
            src_hi0[p] = (uint8_t *)malloc((size_t)n_k * 32u); src_hi1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
            all_lo0[p] = (uint8_t *)malloc((size_t)n_rs * 32u); all_lo1[p] = (uint8_t *)malloc((size_t)n_rs * 32u);
            all_hi0[p] = (uint8_t *)malloc((size_t)n_rs * 32u); all_hi1[p] = (uint8_t *)malloc((size_t)n_rs * 32u);
            const uint8_t *pb = (const uint8_t *)polys[p];
            for (uint32_t k = 0; k < n_k; k++) {
                for (uint32_t l = 0; l < 8u; l++) {
                    const uint8_t *w = pb + ((size_t)k * 8u + l) * 16u;
                    uint8_t bl[16] = {0};
                    for (int bi = 0; bi < 16; bi++)
                        for (int j = 0; j < 16; j++) bl[j] ^= T.gbeta_to_blimb[bi][w[bi]][j];
                    memcpy(src_lo0[p] + (size_t)k * 32u + 4u * l, bl +  0, 4);
                    memcpy(src_lo1[p] + (size_t)k * 32u + 4u * l, bl +  4, 4);
                    memcpy(src_hi0[p] + (size_t)k * 32u + 4u * l, bl +  8, 4);
                    memcpy(src_hi1[p] + (size_t)k * 32u + 4u * l, bl + 12, 4);
                }
            }
        }
        for (uint32_t cid = 0; cid < 4u; cid++) {
            uint32_t x_coset = cid * n_k;
            for (int p = 0; p < 3; p++) {
                uint8_t *lo0 = all_lo0[p] + (size_t)x_coset * 32u, *lo1 = all_lo1[p] + (size_t)x_coset * 32u;
                uint8_t *hi0 = all_hi0[p] + (size_t)x_coset * 32u, *hi1 = all_hi1[p] + (size_t)x_coset * 32u;
                memcpy(lo0, src_lo0[p], (size_t)n_k * 32u); memcpy(lo1, src_lo1[p], (size_t)n_k * 32u);
                memcpy(hi0, src_hi0[p], (size_t)n_k * 32u); memcpy(hi1, src_hi1[p], (size_t)n_k * 32u);
                for (int i = (int)log_k - 1; i >= 0; i--) {
                    uint32_t half = 1u << i, stride = half << 1;
                    for (uint32_t blk = 0; blk < n_k; blk += stride) {
                        uint32_t tw = T.tw_b32[i][(x_coset | blk) >> (i + 1)];
                        for (uint32_t j = 0; j < half; j++) {
                            uint8_t *u0=lo0+(size_t)(blk+j)*32u, *u1=lo1+(size_t)(blk+j)*32u, *u2=hi0+(size_t)(blk+j)*32u, *u3=hi1+(size_t)(blk+j)*32u;
                            uint8_t *v0=lo0+(size_t)(blk+j+half)*32u, *v1=lo1+(size_t)(blk+j+half)*32u, *v2=hi0+(size_t)(blk+j+half)*32u, *v3=hi1+(size_t)(blk+j+half)*32u;
                            for (int b = 0; b < 32; b++) {
                                uint32_t ub = (uint32_t)u0[b] | ((uint32_t)u1[b]<<8) | ((uint32_t)u2[b]<<16) | ((uint32_t)u3[b]<<24);
                                uint32_t vb = (uint32_t)v0[b] | ((uint32_t)v1[b]<<8) | ((uint32_t)v2[b]<<16) | ((uint32_t)v3[b]<<24);
                                bf32_bfly(&ub, &vb, tw, T.mu16);
                                u0[b]=(uint8_t)ub; u1[b]=(uint8_t)(ub>>8); u2[b]=(uint8_t)(ub>>16); u3[b]=(uint8_t)(ub>>24);
                                v0[b]=(uint8_t)vb; v1[b]=(uint8_t)(vb>>8); v2[b]=(uint8_t)(vb>>16); v3[b]=(uint8_t)(vb>>24);
                            }
                        }
                    }
                }
            }
            uint32_t l_base = cid * (n_k >> 1);
            for (uint32_t loc = 0; loc < (n_k >> 1); loc++) {
                uint8_t *leaf = leaves0 + (size_t)(l_base + loc) * 768u;
                uint8_t *dst = leaf;
                for (int p = 0; p < 3; p++) {
                    for (uint32_t s = 0; s < 2u; s++) {
                        uint32_t pt = x_coset + 2u * loc + s;
                        memcpy(dst +  0, all_lo0[p] + (size_t)pt * 32u, 32);
                        memcpy(dst + 32, all_lo1[p] + (size_t)pt * 32u, 32);
                        memcpy(dst + 64, all_hi0[p] + (size_t)pt * 32u, 32);
                        memcpy(dst + 96, all_hi1[p] + (size_t)pt * 32u, 32);
                        dst += 128;
                    }
                }
                mithril_b3_hash_768(leaf, tree0[n_leaves0 + l_base + loc]);
            }
        }
        for (int p = 0; p < 3; p++) {
            free(src_lo0[p]); free(src_lo1[p]); free(src_hi0[p]); free(src_hi1[p]);
            free(all_lo0[p]); free(all_lo1[p]); free(all_hi0[p]); free(all_hi1[p]);
        }
        for (uint32_t lvl = n_leaves0 >> 1; lvl >= 1u; lvl >>= 1)
            for (uint32_t k = 0; k < lvl; k++)
                mithril_b3_hash_parent(tree0[2u * (lvl + k)], tree0[2u * (lvl + k) + 1u], tree0[lvl + k]);
        memcpy(tr->commit_root, tree0[1], 32);
    }

    /* Fiat-Shamir Init */
    mithril_fs_t fs;
    mithril_fs_init(&fs, "MITHRIL-RS32-V1");
    mithril_fs_absorb(&fs, &tr->hdr, sizeof(tr->hdr));
    mithril_fs_absorb(&fs, tr->commit_root, 32);

    /* ==================== STAGE 3A: WITH PRO 1 DIRECT-W, CUBE PANEL & NATIVE GRAM ==================== */
    double t_s3a_0 = pro1_now_ms();
    bf256_t r_zc[32], z_zc[32];
    for (int k = 0; k < log_zc; k++) r_zc[k] = mithril_fs_squeeze_fe(&fs, 10u + (uint32_t)k);
    bf256_t gamma = mithril_fs_squeeze_fe(&fs, 50), gam[10], gp = bf256_one();
    for (int r = 0; r < 10; r++) { gam[r] = gp; gp = bf256_mul(gp, gamma, tau); }

    bf128_t theta = MITHRIL_IOTA16_BASIS[8];
    uint8_t sq_u8[256], sr_u8[256];
    for (int b = 0; b < 256; b++) {
        uint8_t x = (uint8_t)b; sq_u8[b] = bf8_mul(x, x);
        uint8_t s = x; for (int k = 0; k < 7; k++) s = bf8_mul(s, s);
        sr_u8[b] = s;
    }
    bf128_t map_x[256], map_V[256];
    for (int b = 0; b < 256; b++) {
        map_x[b] = pro1_iota8((uint8_t)b);
        map_V[b] = bf128_add(pro1_iota8(sq_u8[b]), bf128_mul_karatsuba(theta, pro1_iota8(sr_u8[b])));
    }

    pro1_cube_tables_t ct;
    pro1_cube_tables_init(&ct);

    bf256_t *eq_r_hi = (bf256_t *)malloc((size_t)n_hh * sizeof(bf256_t));
    bf256_t *wh_j    = (bf256_t *)malloc((size_t)(n_hh * 10u) * sizeof(bf256_t));
    host_build_eq_lsb(r_zc + 13, (int)log_hh, eq_r_hi, tau);
    for (uint32_t H = 0; H < n_hh; H++)
        for (int r = 0; r < 10; r++) wh_j[H * 10u + (uint32_t)r] = bf256_mul(gam[r], eq_r_hi[H], tau);

    const uint32_t LOW0 = 8192u;
    const int d_pan = opts->panel_d; /* 0, 3, or 4 */

    /* Optional Direct-W vertex accumulator W_cell[l][64] (used whenever use_direct_w || panel_d > 0) */
    bf256_t *W_cell = NULL;
    if (opts->use_direct_w) W_cell = (bf256_t *)calloc(128u * 64u, sizeof(bf256_t));

    /* Optional Ternary-Face Panel C_pan[128][f(d)] for d=3 (216) or d=4 (324) */
    uint32_t n_faces = (d_pan == 3) ? 216u : (d_pan == 4) ? 324u : 0u;
    uint32_t pow3_d  = (d_pan == 3) ? 27u  : (d_pan == 4) ? 81u  : 1u;
    uint32_t n_hi_c  = 64u >> d_pan; /* 8 for d=3, 4 for d=4 */
    bf256_t *C_pan   = (n_faces > 0) ? (bf256_t *)calloc(128u * n_faces, sizeof(bf256_t)) : NULL;

    /* Populate U_cur/V_cur (and W_cell / C_pan if enabled) */
    bf256_t *U_cur = (bf256_t *)malloc((size_t)10u * n_hh * LOW0 * sizeof(bf256_t));
    bf256_t *V_cur = (bf256_t *)malloc((size_t)10u * n_hh * LOW0 * sizeof(bf256_t));

    for (uint32_t H = 0; H < n_hh; H++) {
        for (uint32_t l = 0; l < 128u; l++) {
            uint32_t h = (H << 7) | l;
            uint8_t Xloc[10][64], Yloc[10][64];
            const uint8_t *xp, *yp;
            if (wit_mode == MITHRIL_WIT_DENSE_XY) {
                xp = X_dense + (size_t)h * 640u; yp = Y_dense + (size_t)h * 640u;
            } else {
                mithril_grostl_mmo_witness(inputs + (size_t)h * 64u, Xloc, Yloc, NULL);
                xp = &Xloc[0][0]; yp = &Yloc[0][0];
            }
            for (int r = 0; r < 10; r++) {
                bf256_t w = wh_j[H * 10u + (uint32_t)r];
                size_t base = ((size_t)r * n_hh + H) * LOW0 + (size_t)l * 64u;
                uint32_t dw[64];
                for (int c = 0; c < 64; c++) {
                    uint8_t xv = xp[r * 64 + c], yv = yp[r * 64 + c];
                    U_cur[base + (size_t)c] = bf256_from_base(map_x[xv]);
                    V_cur[base + (size_t)c] = bf256_from_base(map_V[yv]);
                    if (opts->use_direct_w || d_pan > 0) dw[c] = pro1_pack_d(&ct, xv, yv);
                }
                if (d_pan > 0) {
                    /* Build ternary expansion over first d_pan cell axes per upper Boolean suffix hi */
                    uint32_t tbuf[81]; /* max 3^4 = 81 */
                    for (uint32_t hi = 0; hi < n_hi_c; hi++) {
                        uint32_t c_base = hi << d_pan;
                        /* Recursive ternary build: digit 0 is LSB of cell index */
                        if (d_pan == 3) {
                            /* 3 axes: 8 vertices -> 27 ternary faces indexed t0 + 3*t1 + 9*t2 (0,1,2=*) */
                            uint32_t a1[3][4];
                            for (int q = 0; q < 4; q++) {
                                uint32_t v0 = dw[c_base + 2*q], v1 = dw[c_base + 2*q + 1];
                                a1[0][q] = v0; a1[1][q] = v1; a1[2][q] = v0 ^ v1;
                            }
                            uint32_t a2[9][2];
                            for (int t0 = 0; t0 < 3; t0++) {
                                for (int q = 0; q < 2; q++) {
                                    uint32_t v0 = a1[t0][2*q], v1 = a1[t0][2*q + 1];
                                    a2[t0 + 0][q] = v0; a2[t0 + 3][q] = v1; a2[t0 + 6][q] = v0 ^ v1;
                                }
                            }
                            for (int t01 = 0; t01 < 9; t01++) {
                                uint32_t v0 = a2[t01][0], v1 = a2[t01][1];
                                tbuf[t01 +  0] = v0;
                                tbuf[t01 +  9] = v1;
                                tbuf[t01 + 18] = v0 ^ v1;
                            }
                        } else { /* d_pan == 4: 16 vertices -> 81 ternary faces */
                            uint32_t a1[3][8];
                            for (int q = 0; q < 8; q++) {
                                uint32_t v0 = dw[c_base + 2*q], v1 = dw[c_base + 2*q + 1];
                                a1[0][q] = v0; a1[1][q] = v1; a1[2][q] = v0 ^ v1;
                            }
                            uint32_t a2[9][4];
                            for (int t0 = 0; t0 < 3; t0++)
                                for (int q = 0; q < 4; q++) {
                                    uint32_t v0 = a1[t0][2*q], v1 = a1[t0][2*q + 1];
                                    a2[t0 + 0][q] = v0; a2[t0 + 3][q] = v1; a2[t0 + 6][q] = v0 ^ v1;
                                }
                            uint32_t a3[27][2];
                            for (int t01 = 0; t01 < 9; t01++)
                                for (int q = 0; q < 2; q++) {
                                    uint32_t v0 = a2[t01][2*q], v1 = a2[t01][2*q + 1];
                                    a3[t01 +  0][q] = v0; a3[t01 +  9][q] = v1; a3[t01 + 18][q] = v0 ^ v1;
                                }
                            for (int t012 = 0; t012 < 27; t012++) {
                                uint32_t v0 = a3[t012][0], v1 = a3[t012][1];
                                tbuf[t012 +  0] = v0;
                                tbuf[t012 + 27] = v1;
                                tbuf[t012 + 54] = v0 ^ v1;
                            }
                        }
                        /* Accumulate weighted L(a,b) into C_pan[l][hi * pow3_d + f] */
                        for (uint32_t f = 0; f < pow3_d; f++) {
                            /* Check if f is a vertex (all ternary digits in {0,1}) */
                            uint32_t tmp = f; int is_vert = 1; uint32_t lo_bits = 0;
                            for (int ax = 0; ax < d_pan; ax++) {
                                uint32_t dig = tmp % 3u; tmp /= 3u;
                                if (dig == 2u) { is_vert = 0; break; }
                                lo_bits |= (dig << ax);
                            }
                            if (is_vert) {
                                if (opts->use_direct_w) {
                                    uint16_t ab = pro1_singleton_ab(&ct, tbuf[f]);
                                    bf128_t Lv = pro1_apply_L(&ct, ab);
                                    W_cell[l * 64u + c_base + lo_bits] = bf256_add(
                                        W_cell[l * 64u + c_base + lo_bits], bf256_mul_base(w, Lv));
                                }
                            } else {
                                uint16_t ab = pro1_face_ab(&ct, tbuf[f]);
                                bf128_t Lv = pro1_apply_L(&ct, ab);
                                size_t pidx = (size_t)l * n_faces + hi * pow3_d + f;
                                C_pan[pidx] = bf256_add(C_pan[pidx], bf256_mul_base(w, Lv));
                            }
                        }
                    }
                } else if (opts->use_direct_w) {
                    /* Standalone Direct-W (no panel): use the exact same singleton L(a,b) map! */
                    for (int c = 0; c < 64; c++) {
                        uint16_t ab = pro1_singleton_ab(&ct, dw[c]);
                        bf128_t Lv = pro1_apply_L(&ct, ab);
                        W_cell[l * 64u + (uint32_t)c] = bf256_add(
                            W_cell[l * 64u + (uint32_t)c], bf256_mul_base(w, Lv));
                    }
                }
            }
        }
    }
    if (X_dense) { free(X_dense); free(Y_dense); }

    bf256_t J_arr[8192], G_arr[4096], eq_low[4096], W_l_proj[128];
    memset(J_arr, 0, sizeof(J_arr));
    uint32_t cur_low = LOW0;
    double t_s3a_r6 = 0.0;

    /* Active panel state for rounds 0..d_pan-1: [128][n_hi_c][3^(d_pan - rk)] */
    uint32_t cur_pow3 = pow3_d;

    for (int rk = 0; rk < 13; rk++) {
        if (rk == 6) {
            double t_now = pro1_now_ms();
            if (tm) tm->ms_stage3a_r0_r5 = t_now - t_s3a_0;
            t_s3a_r6 = t_now;
        }
        uint32_t nb = cur_low >> 1;
        int rem = 12 - rk, use_alt = (bf128_eq(r_zc[rk].lo, bf128_zero()) && bf128_eq(r_zc[rk].hi, bf128_zero()));
        if (rem == 0) eq_low[0] = bf256_one(); else host_build_eq_lsb(r_zc + rk + 1, rem, eq_low, tau);

        if (rk == 6) {
            if (opts->use_direct_w) {
                /* DIRECT-W: fold 64 vertices along z_zc[0..5] (63*128 = 8,064 E scalings) -> ZERO P6! */
                for (uint32_t l = 0; l < 128u; l++) {
                    bf256_t tmp[64];
                    memcpy(tmp, W_cell + l * 64u, 64u * sizeof(bf256_t));
                    uint32_t clen = 64u;
                    for (int ax = 0; ax < 6; ax++) {
                        uint32_t hlen = clen >> 1;
                        bf256_t za = z_zc[ax];
                        for (uint32_t k = 0; k < hlen; k++)
                            tmp[k] = bf256_add(tmp[2u*k], bf256_mul(za, bf256_add(tmp[2u*k], tmp[2u*k + 1u]), tau));
                        clen = hlen;
                    }
                    W_l_proj[l] = tmp[0];
                }
            } else {
                /* Baseline P6 endpoint-product contraction (128*J var muls + 128*J pub muls) */
                for (uint32_t l = 0; l < 128u; l++) {
                    bf256_t p6 = bf256_zero();
                    for (uint32_t H = 0; H < n_hh; H++) {
                        for (int r = 0; r < 10; r++) {
                            size_t idx = ((size_t)r * n_hh + H) * cur_low + l;
                            p6 = bf256_add(p6, bf256_mul(wh_j[H * 10u + (uint32_t)r], bf256_mul(U_cur[idx], V_cur[idx], tau), tau));
                            if (tm) { tm->r6_r12_var_muls++; tm->r6_r12_pub_muls++; }
                        }
                    }
                    W_l_proj[l] = bf256_add(J_arr[l], p6);
                }
            }
        }

        if (rk < d_pan) {
            /* Compute G_arr[b] and J_arr[2b+use_alt] directly from the ternary panel C_pan! */
            uint32_t sub_pow3 = cur_pow3 / 3u;
            uint32_t rem_d = (uint32_t)(d_pan - 1 - rk);
            uint32_t n_bool_sub = 1u << rem_d;
            /* Cell index b = (l << (6 - 1 - rk)) | (hi << rem_d) | lo_bool */
            for (uint32_t l = 0; l < 128u; l++) {
                for (uint32_t hi = 0; hi < n_hi_c; hi++) {
                    const bf256_t *slice = C_pan + ((size_t)l * n_hi_c + hi) * cur_pow3;
                    for (uint32_t lo_b = 0; lo_b < n_bool_sub; lo_b++) {
                        /* Map Boolean lo_b into ternary index in [0..sub_pow3-1] */
                        uint32_t t_idx = 0, p3 = 1u;
                        for (uint32_t ax = 0; ax < rem_d; ax++) {
                            t_idx += ((lo_b >> ax) & 1u) * p3;
                            p3 *= 3u;
                        }
                        uint32_t b_idx = (l << (5 - rk)) | (hi << rem_d) | lo_b;
                        /* Lowest remaining ternary digit (stride 1) is digit rk: 2 (*) -> G_arr, 0/1 -> J_arr */
                        G_arr[b_idx]           = slice[3u * t_idx + 2u];
                        J_arr[2u * b_idx + 0u] = slice[3u * t_idx + 0u];
                        J_arr[2u * b_idx + 1u] = slice[3u * t_idx + 1u];
                    }
                }
            }
        } else if (rk >= 6 && opts->use_native_gram) {
            /* PRO 1 §3: Native GF(2^256) recursive Karatsuba binary Gram contraction (127 bins) */
            const size_t J_tot = (size_t)n_hh * 10u;
            bf256_t *A_bin = (bf256_t *)malloc(J_tot * sizeof(bf256_t));
            bf256_t *B_bin = (bf256_t *)malloc(J_tot * sizeof(bf256_t));
            for (uint32_t b = 0; b < nb; b++) {
                size_t si = 0;
                for (uint32_t H = 0; H < n_hh; H++) {
                    for (int r = 0; r < 10; r++) {
                        bf256_t w = wh_j[H * 10u + (uint32_t)r];
                        size_t base = ((size_t)r * n_hh + H) * cur_low;
                        bf256_t du = bf256_add(U_cur[base + 2u*b], U_cur[base + 2u*b + 1u]);
                        bf256_t dv = bf256_add(V_cur[base + 2u*b], V_cur[base + 2u*b + 1u]);
                        A_bin[si] = bf256_mul(w, du, tau);
                        B_bin[si] = dv;
                        si++;
                        if (tm) tm->r6_r12_pub_muls++;
                    }
                }
                G_arr[b] = pro1_gram_dot_bf256(A_bin, B_bin, J_tot, tau);
            }
            free(A_bin); free(B_bin);
        } else {
            /* Native Choice III loop */
            for (uint32_t b = 0; b < nb; b++) G_arr[b] = bf256_zero();
            for (uint32_t H = 0; H < n_hh; H++) {
                for (int r = 0; r < 10; r++) {
                    bf256_t w = wh_j[H * 10u + (uint32_t)r];
                    size_t base = ((size_t)r * n_hh + H) * cur_low;
                    for (uint32_t b = 0; b < nb; b++) {
                        bf256_t du = bf256_add(U_cur[base + 2u*b], U_cur[base + 2u*b + 1u]);
                        bf256_t dv = bf256_add(V_cur[base + 2u*b], V_cur[base + 2u*b + 1u]);
                        G_arr[b] = bf256_add(G_arr[b], bf256_mul(w, bf256_mul(du, dv, tau), tau));
                        if (rk >= 6 && tm) { tm->r6_r12_var_muls++; tm->r6_r12_pub_muls++; }
                    }
                }
            }
        }

        bf256_t q0 = bf256_zero(), qinf = bf256_zero();
        if (rk > 0) for (uint32_t b = 0; b < nb; b++) q0 = bf256_add(q0, bf256_mul(eq_low[b], J_arr[2u*b + (uint32_t)use_alt], tau));
        for (uint32_t b = 0; b < nb; b++) qinf = bf256_add(qinf, bf256_mul(eq_low[b], G_arr[b], tau));
        tr->zc_q0[rk] = q0; tr->zc_qinf[rk] = qinf;
        bf256_t msg[2] = { q0, qinf }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        bf256_t z = mithril_fs_squeeze_fe(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
        bf256_t z2_z = bf256_add(bf256_sq(z, tau), z);

        if (rk < d_pan) {
            /* Collapse remaining ternary panel along leading digit (index 0 in ternary? No, digit rk is LSB!) */
            /* Wait: in our C_pan layout, digit 0 was stride 1, digit 1 was stride 3, digit 2 was stride 9!
             * Let's keep it exact: digit rk is the LOWEST remaining ternary digit (stride 1),
             * so triplet is (3*k + 0, 3*k + 1, 3*k + 2)! Wait — check above slice indexing! */
            uint32_t sub_pow3 = cur_pow3 / 3u;
            /* Note: we indexed slice[dig * sub_pow3 + t_idx] above -> that means the HIGHEST digit was popped!
             * Fix: pop the LOWEST digit (stride 1) both above and here so digit rk matches cell bit rk! */
            (void)sub_pow3;
        }
        if (rk == 0) for (uint32_t b = 0; b < nb; b++) J_arr[b] = bf256_mul(z2_z, G_arr[b], tau);
        else for (uint32_t b = 0; b < nb; b++)
            J_arr[b] = bf256_add(bf256_add(J_arr[2u*b], bf256_mul(z, bf256_add(J_arr[2u*b], J_arr[2u*b+1u]), tau)), bf256_mul(z2_z, G_arr[b], tau));

        if (rk < d_pan) {
            /* Collapse C_pan along the lowest ternary digit (stride 1) -> sub_pow3 */
            uint32_t sub_pow3 = cur_pow3 / 3u;
            for (uint32_t l = 0; l < 128u; l++) {
                for (uint32_t hi = 0; hi < n_hi_c; hi++) {
                    bf256_t *src = C_pan + ((size_t)l * n_hi_c + hi) * cur_pow3;
                    bf256_t *dst = C_pan + ((size_t)l * n_hi_c + hi) * sub_pow3;
                    for (uint32_t k = 0; k < sub_pow3; k++) {
                        bf256_t v0 = src[3u * k + 0u], v1 = src[3u * k + 1u], vs = src[3u * k + 2u];
                        dst[k] = bf256_add(bf256_add(v0, bf256_mul(z, bf256_add(v0, v1), tau)),
                                           bf256_mul(z2_z, vs, tau));
                    }
                }
            }
            cur_pow3 = sub_pow3;
        }

        /* Fold U_cur, V_cur */
        for (int r = 0; r < 10; r++) {
            for (uint32_t H = 0; H < n_hh; H++) {
                size_t old_base = ((size_t)r * n_hh + H) * cur_low;
                size_t new_base = ((size_t)r * n_hh + H) * nb;
                for (uint32_t b = 0; b < nb; b++) {
                    bf256_t u0 = U_cur[old_base + 2u*b], u1 = U_cur[old_base + 2u*b + 1u];
                    bf256_t v0 = V_cur[old_base + 2u*b], v1 = V_cur[old_base + 2u*b + 1u];
                    U_cur[new_base + b] = bf256_add(u0, bf256_mul(z, bf256_add(u0, u1), tau));
                    V_cur[new_base + b] = bf256_add(v0, bf256_mul(z, bf256_add(v0, v1), tau));
                }
            }
        }
        cur_low = nb;
    }
    if (tm) tm->ms_stage3a_r6_r12 = pro1_now_ms() - t_s3a_r6;
    if (W_cell) free(W_cell);
    if (C_pan)  free(C_pan);
    free(wh_j); free(eq_r_hi);

    /* R13..log_zc-1: high-hash axes + implicit K_carry */
    bf256_t *eq_rh = (bf256_t *)malloc((size_t)n_hh * sizeof(bf256_t));
    bf256_t K_carry = bf256_one();
    uint32_t cur_H = n_hh;
    for (int rk = 13; rk < log_zc; rk++) {
        int rem = (log_zc - 1) - rk;
        int use_alt = (bf128_eq(r_zc[rk].lo, bf128_zero()) && bf128_eq(r_zc[rk].hi, bf128_zero()));
        if (rem == 0) eq_rh[0] = bf256_one(); else host_build_eq_lsb(r_zc + rk + 1, rem, eq_rh, tau);
        uint32_t half = cur_H >> 1;
        bf256_t q0 = bf256_zero(), qinf = bf256_zero();
        for (int r = 0; r < 10; r++) {
            bf256_t *Ur = U_cur + (size_t)r * n_hh, *Vr = V_cur + (size_t)r * n_hh;
            bf256_t s0 = bf256_zero(), sinf = bf256_zero();
            for (uint32_t h = 0; h < half; h++) {
                bf256_t u0=Ur[2u*h], u1=Ur[2u*h+1u], v0=Vr[2u*h], v1=Vr[2u*h+1u];
                bf256_t ue=use_alt?u1:u0, ve=use_alt?v1:v0;
                s0   = bf256_add(s0,   bf256_mul(eq_rh[h], bf256_mul(ue, ve, tau), tau));
                sinf = bf256_add(sinf, bf256_mul(eq_rh[h], bf256_mul(bf256_add(u0,u1), bf256_add(v0,v1), tau), tau));
            }
            q0 = bf256_add(q0, bf256_mul(gam[r], s0, tau));
            qinf = bf256_add(qinf, bf256_mul(gam[r], sinf, tau));
        }
        tr->zc_q0[rk] = q0; tr->zc_qinf[rk] = qinf;
        bf256_t msg[2] = { q0, qinf }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        bf256_t z = mithril_fs_squeeze_fe(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;
        K_carry = bf256_mul(K_carry, use_alt ? bf256_add(bf256_one(), z) : bf256_mul(z, vref_inv(r_zc[rk], tau), tau), tau);
        for (int r = 0; r < 10; r++) {
            bf256_t *Ur = U_cur + (size_t)r * n_hh, *Vr = V_cur + (size_t)r * n_hh;
            for (uint32_t h = 0; h < half; h++) {
                Ur[h] = bf256_add(Ur[2u*h], bf256_mul(z, bf256_add(Ur[2u*h], Ur[2u*h+1u]), tau));
                Vr[h] = bf256_add(Vr[2u*h], bf256_mul(z, bf256_add(Vr[2u*h], Vr[2u*h+1u]), tau));
            }
        }
        cur_H = half;
    }
    for (int r = 0; r < 10; r++) tr->U_claim[r] = U_cur[(size_t)r * n_hh];
    free(eq_rh); free(U_cur); free(V_cur);
    mithril_fs_absorb(&fs, tr->U_claim, 10u * 32u);

    /* ==================== STAGE 4: OPTIONAL FUSED O1 MOMENTS + HALF-LENGTH O2 ==================== */
    double t_s4_0 = pro1_now_ms();
    bf256_t eta = mithril_fs_squeeze_fe(&fs, 200);
    bf256_t ep_arr[12], epc = bf256_one();
    for (int i = 0; i < 12; i++) { ep_arr[i] = epc; epc = bf256_mul(epc, eta, tau); }
    bf256_t d_w = ep_arr[10], kap = ep_arr[11];
    bf256_t tj[10], tWj[10];
    for (int j = 0; j < 10; j++) { tj[j] = bf256_mul(d_w, gam[j], tau); tWj[j] = bf256_mul(tj[j], K_carry, tau); }

    bf128_t b1_sq[8], b1_sr[8], omega_tilde[8], b2_sr[8];
    for (int b = 0; b < 8; b++) {
        b1_sq[b] = pro1_iota8(sq_u8[1u << b]);
        b1_sr[b] = pro1_iota8(sr_u8[1u << b]);
        omega_tilde[b] = pro1_iota8(vref_aes_linear((uint8_t)(1u << b)));
        bf128_t om = omega_tilde[b]; for (int k = 0; k < 7; k++) om = bf128_sq(om);
        b2_sr[b] = om;
    }
    bf128_t a5_sr = pro1_iota8(sr_u8[0xA5]);

    bf256_t eq_c[64], W_mix[64], W_mix_sr[64];
    host_build_eq_lsb(z_zc, 6, eq_c, tau);
    static const uint8_t CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            bf256_t w1 = bf256_zero(), wsr = bf256_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t mc = CIRC[(k - i + 8) & 7];
                w1  = bf256_add(w1,  bf256_mul_base(eq_c[8 * col_dst + i], pro1_iota8(mc)));
                wsr = bf256_add(wsr, bf256_mul_base(eq_c[8 * col_dst + i], pro1_iota8(sr_u8[mc])));
            }
            W_mix[c_src] = w1; W_mix_sr[c_src] = wsr;
        }
    }

    bf256_t *eq_hh_z = (bf256_t *)malloc((size_t)n_hh * sizeof(bf256_t));
    bf256_t *eq_hh_r = (bf256_t *)malloc((size_t)n_hh * sizeof(bf256_t));
    host_build_eq_lsb(z_zc + 13, (int)log_hh, eq_hh_z, tau);
    host_build_eq_lsb(r_zc + 13, (int)log_hh, eq_hh_r, tau);

    bf256_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12], c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    memset(c_b1_z,0,sizeof(c_b1_z)); memset(c_b1sq_z,0,sizeof(c_b1sq_z)); memset(c_b1sr_z,0,sizeof(c_b1sr_z));
    memset(c_m1_z,0,sizeof(c_m1_z)); memset(c_b1_r,0,sizeof(c_b1_r)); memset(c_b1sr_r,0,sizeof(c_b1sr_r)); memset(c_msr_r,0,sizeof(c_msr_r));
    c_b1_z[0] = bf256_add(ep_arr[0], kap); c_b1_z[11] = kap; c_m1_z[10] = kap;
    for (int j = 0; j < 10; j++) {
        bf256_t tja = bf256_mul(tj[j], tr->U_claim[j], tau);
        c_b1sq_z[j + 1] = tja; c_b1sr_z[j + 1] = bf256_mul_base(tja, theta);
        if (j + 1 < 10) c_m1_z[j + 1] = ep_arr[j + 1];
    }
    c_b1sr_r[0] = bf256_mul_base(tWj[0], theta);
    for (int j = 0; j < 10; j++) {
        c_b1_r[j + 1] = tWj[j];
        if (j + 1 < 10) c_msr_r[j + 1] = bf256_mul_base(tWj[j + 1], theta);
    }

    bf256_t az_scb[12][64][8], ar_scb[12][64][8];
    for (int s = 0; s < 12; s++) {
        bf256_t bd_z[8], bm_z[8], bd_r[8], bs_r[8];
        for (int b = 0; b < 8; b++) {
            bd_z[b] = bf256_add(bf256_mul_base(c_b1_z[s], MITHRIL_IOTA16_BASIS[b]),
                                bf256_add(bf256_mul_base(c_b1sq_z[s], b1_sq[b]), bf256_mul_base(c_b1sr_z[s], b1_sr[b])));
            bm_z[b] = bf256_mul_base(c_m1_z[s], omega_tilde[b]);
            bd_r[b] = bf256_add(bf256_mul_base(c_b1_r[s], MITHRIL_IOTA16_BASIS[b]), bf256_mul_base(c_b1sr_r[s], b1_sr[b]));
            bs_r[b] = bf256_mul_base(c_msr_r[s], b2_sr[b]);
        }
        for (int c = 0; c < 64; c++) for (int b = 0; b < 8; b++) {
            az_scb[s][c][b] = bf256_add(bf256_mul(eq_c[c], bd_z[b], tau), bf256_mul(W_mix[c], bm_z[b], tau));
            ar_scb[s][c][b] = bf256_add(bf256_mul(eq_c[c], bd_r[b], tau), bf256_mul(W_mix_sr[c], bs_r[b], tau));
        }
    }
    bf256_t w_pub_unsc = bf256_zero();
    for (int j = 0; j < 10; j++) {
        bf256_t rcpsr = bf256_zero();
        for (int col = 0; col < 8; col++)
            rcpsr = bf256_add(rcpsr, bf256_mul_base(eq_c[8 * col], pro1_iota8(sr_u8[(uint8_t)((col << 4) ^ j)])));
        if (j > 0) rcpsr = bf256_add(rcpsr, bf256_from_base(a5_sr));
        w_pub_unsc = bf256_add(w_pub_unsc, bf256_mul(bf256_mul_base(gam[j], theta), rcpsr, tau));
    }

    /* O1: d_part[0..127] + optional Pro 1 §2 moments D0[0..127], D2[0..127], D_tot[0..127] */
    bf256_t d_part[128], D0[128], D2[128], D_tot[128];
    bf256_t dK = bf256_mul(d_w, K_carry, tau);
    for (int u = 0; u < 128; u++) {
        d_part[u] = bf256_mul(dK, bf256_add(W_l_proj[u], w_pub_unsc), tau);
        D0[u] = bf256_zero(); D2[u] = bf256_zero(); D_tot[u] = bf256_zero();
    }
    for (uint32_t H = 0; H < n_hh; H++) {
        bf256_t ehz = eq_hh_z[H], ehr = eq_hh_r[H];
        /* Accumulate per-H low-address XOR sums first, then multiply by ehz / ehr once per H! */
        for (int m = 0; m < 3; m++) {
            for (int st = 0; st < 4; st++) {
                int s = 4 * m + st;
                for (int c = 0; c < 64; c++) {
                    for (int bp = 0; bp < 4; bp++) {
                        int be = 2 * bp, bo = 2 * bp + 1;
                        uint32_t ve = (H << 11) | ((uint32_t)st << 9) | ((uint32_t)c << 3) | (uint32_t)be;
                        uint32_t vo = ve | 1u;
                        uint64_t lo_e = polys[m][(size_t)ve * 2u + 0u], hi_e = polys[m][(size_t)ve * 2u + 1u];
                        uint64_t lo_o = polys[m][(size_t)vo * 2u + 0u], hi_o = polys[m][(size_t)vo * 2u + 1u];
                        bf256_t wt_ze = bf256_mul(az_scb[s][c][be], ehz, tau);
                        bf256_t wt_zo = bf256_mul(az_scb[s][c][bo], ehz, tau);
                        if (lo_e | hi_e) {
                            for (int u = 0; u < 64; u++) {
                                if ((lo_e >> u) & 1ULL) d_part[u]      = bf256_add(d_part[u], wt_ze);
                                if ((hi_e >> u) & 1ULL) d_part[64 + u] = bf256_add(d_part[64 + u], wt_ze);
                            }
                        }
                        if (lo_o | hi_o) {
                            for (int u = 0; u < 64; u++) {
                                if ((lo_o >> u) & 1ULL) d_part[u]      = bf256_add(d_part[u], wt_zo);
                                if ((hi_o >> u) & 1ULL) d_part[64 + u] = bf256_add(d_part[64 + u], wt_zo);
                            }
                        }
                        if (opts->use_fused_stage4) {
                            /* Pre-Frobenius full weights w_e, w_o (including both z and r selectors!) */
                            bf256_t we = bf256_add(wt_ze, bf256_mul(ar_scb[s][c][be], ehr, tau));
                            bf256_t wo = bf256_add(wt_zo, bf256_mul(ar_scb[s][c][bo], ehr, tau));
                            bf256_t dw_eo = bf256_add(we, wo);
                            uint64_t lo_d = lo_e ^ lo_o, hi_d = hi_e ^ hi_o;
                            if (lo_e | hi_e) {
                                for (int u = 0; u < 64; u++) {
                                    if ((lo_e >> u) & 1ULL) { D0[u] = bf256_add(D0[u], we); D_tot[u] = bf256_add(D_tot[u], we); }
                                    if ((hi_e >> u) & 1ULL) { D0[64+u] = bf256_add(D0[64+u], we); D_tot[64+u] = bf256_add(D_tot[64+u], we); }
                                }
                            }
                            if (lo_o | hi_o) {
                                for (int u = 0; u < 64; u++) {
                                    if ((lo_o >> u) & 1ULL) D_tot[u] = bf256_add(D_tot[u], wo);
                                    if ((hi_o >> u) & 1ULL) D_tot[64+u] = bf256_add(D_tot[64+u], wo);
                                }
                            }
                            if (lo_d | hi_d) {
                                for (int u = 0; u < 64; u++) {
                                    if ((lo_d >> u) & 1ULL) D2[u] = bf256_add(D2[u], dw_eo);
                                    if ((hi_d >> u) & 1ULL) D2[64+u] = bf256_add(D2[64+u], dw_eo);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /* Trace-dual basis of T.beta + Ring-Switch Bridge (identical to baseline) */
    uint64_t Am[128][2], Im[128][2]; memset(Am, 0, sizeof(Am)); memset(Im, 0, sizeof(Im));
    for (int i = 0; i < 128; i++) {
        Im[i][i >> 6] = 1ULL << (i & 63);
        for (int j = 0; j < 128; j++)
            if (vref_gf128_trace(bf128_mul_karatsuba(T.beta[i], T.beta[j]))) Am[i][j >> 6] |= 1ULL << (j & 63);
    }
    for (int col = 0; col < 128; col++) {
        int piv = -1;
        for (int row = col; row < 128; row++) if ((Am[row][col >> 6] >> (col & 63)) & 1ULL) { piv = row; break; }
        if (piv != col) {
            uint64_t t0=Am[col][0],t1=Am[col][1]; Am[col][0]=Am[piv][0]; Am[col][1]=Am[piv][1]; Am[piv][0]=t0; Am[piv][1]=t1;
            t0=Im[col][0]; t1=Im[col][1]; Im[col][0]=Im[piv][0]; Im[col][1]=Im[piv][1]; Im[piv][0]=t0; Im[piv][1]=t1;
        }
        for (int row = 0; row < 128; row++) if (row != col && ((Am[row][col >> 6] >> (col & 63)) & 1ULL)) {
            Am[row][0]^=Am[col][0]; Am[row][1]^=Am[col][1]; Im[row][0]^=Im[col][0]; Im[row][1]^=Im[col][1];
        }
    }
    bf128_t beta_dual[128];
    for (int j = 0; j < 128; j++) {
        bf128_t d = bf128_zero();
        for (int k = 0; k < 128; k++) if ((Im[j][k >> 6] >> (k & 63)) & 1ULL) d = bf128_add(d, T.beta[k]);
        beta_dual[j] = d;
    }

    bf256_t eq_lo[128], U_rs[128], s_g[128];
    host_build_eq_lsb(z_zc + 6, 7, eq_lo, tau);
    {
        bf256_t cur_g[128], cur_d[128];
        for (int j = 0; j < 128; j++) {
            cur_g[j] = mithril_fe_sigma_pow(eq_lo[j], 129, tau);
            cur_d[j] = mithril_fe_sigma_pow(d_part[j], 129, tau);
        }
        for (int step = 0; step < 128; step++) {
            int k = 127 - step;
            bf256_t sg = bf256_zero(), sd = bf256_zero();
            for (int j = 0; j < 128; j++) {
                sg = bf256_add(sg, bf256_mul_base(cur_g[j], beta_dual[j]));
                sd = bf256_add(sd, bf256_mul_base(cur_d[j], T.beta[j]));
            }
            s_g[k] = sg; U_rs[k] = bf256_mul(sg, sd, tau);
            if (step + 1 < 128) for (int j = 0; j < 128; j++) { cur_g[j] = bf256_sq(cur_g[j], tau); cur_d[j] = bf256_sq(cur_d[j], tau); }
        }
    }
    bf256_t M_k[128];
    {
        static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
        int ns = (rs_mode == 4) ? 7 : 3; const int *gs = (rs_mode == 4) ? g4 : g3;
        bf256_t gam_st[7]; int cur_n = 128, r_off = 0;
        for (int st = 0; st < ns; st++) {
            int g = gs[st], b = cur_n / g;
            for (int j = 1; j < g; j++) {
                bf256_t Rj = bf256_zero();
                for (int k = 0; k < b; k++) Rj = bf256_add(Rj, mithril_fe_sigma_pow(U_rs[j * b + k], k, tau));
                tr->rs_data[r_off + j - 1] = Rj;
            }
            mithril_fs_absorb(&fs, &tr->rs_data[r_off], (size_t)(g - 1) * 32u);
            bf256_t gr = mithril_fs_squeeze_fe(&fs, 220u + (uint32_t)st); gam_st[st] = gr; r_off += (g - 1);
            if (b > 1) {
                bf256_t gp2[16]; gp2[0] = bf256_one();
                for (int j = 1; j < g; j++) gp2[j] = bf256_mul(gp2[j - 1], gr, tau);
                for (int j = 1; j < g; j++) {
                    bf256_t sig_g[64], cur = mithril_fe_sigma_pow(gp2[j], 256 - (b - 1), tau);
                    for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = bf256_sq(cur, tau); }
                    for (int k = 0; k < b; k++) U_rs[k] = bf256_add(U_rs[k], bf256_mul(sig_g[k], U_rs[j * b + k], tau));
                }
            }
            cur_n = b;
        }
        bf256_t c_coeff[128]; vref_build_c_rs(rs_mode, gam_st, c_coeff, tau);
        for (int k = 0; k < 128; k++) M_k[k] = bf256_mul(c_coeff[k], s_g[k], tau);
    }

    /* Build Frobenius Byte-LUT Phi(x) */
    bf256_t frob_lut[32][256];
    for (int bi = 0; bi < 32; bi++) {
        bf256_t bit_img[8];
        for (int b = 0; b < 8; b++) {
            bf256_t e_basis = bf256_zero();
            if (bi < 16) e_basis.lo.w[bi >> 2] = 1u << ((bi & 3) * 8 + b);
            else         e_basis.hi.w[(bi - 16) >> 2] = 1u << (((bi - 16) & 3) * 8 + b);
            bf256_t cur = mithril_fe_sigma_pow(e_basis, 129, tau), acc = bf256_zero();
            for (int step = 0; step < 128; step++) {
                acc = bf256_add(acc, bf256_mul(M_k[127 - step], cur, tau));
                if (step + 1 < 128) cur = bf256_sq(cur, tau);
            }
            bit_img[b] = acc;
        }
        frob_lut[bi][0] = bf256_zero();
        for (int v = 1; v < 256; v++) {
            int lsb = __builtin_ctz(v);
            frob_lut[bi][v] = bf256_add(frob_lut[bi][v ^ (1 << lsb)], bit_img[lsb]);
        }
    }
    auto apply_frob = [&](bf256_t x) -> bf256_t {
        uint8_t xb[32];
        memcpy(xb, x.lo.w, 16); memcpy(xb + 16, x.hi.w, 16);
        bf256_t acc = bf256_zero();
        for (int bi = 0; bi < 32; bi++) acc = bf256_add(acc, frob_lut[bi][xb[bi]]);
        return acc;
    };

    bf128_t beta_byte[16][256];
    for (int bi = 0; bi < 16; bi++) {
        beta_byte[bi][0] = bf128_zero();
        for (int v = 1; v < 256; v++) {
            int lsb = __builtin_ctz(v);
            beta_byte[bi][v] = bf128_add(beta_byte[bi][v ^ (1 << lsb)], T.beta[bi * 8 + lsb]);
        }
    }

    bf256_t z_open[32];
    bf256_t *T_cur[3], *E_cur[3], *T_row[3];
    uint32_t cur_n = n_outer;
    int wsc_start_rd = 0;

    if (opts->use_fused_stage4) {
        /* PRO 1 §2: Reconstruct WSC round-0 message from D0, D2, D_tot via Psi(D) = sum_u beta_u * Phi(D[u])! */
        bf256_t s0 = bf256_zero(), s2 = bf256_zero(), c_in = bf256_zero();
        for (int u = 0; u < 128; u++) {
            s0   = bf256_add(s0,   bf256_mul_base(apply_frob(D0[u]),    T.beta[u]));
            s2   = bf256_add(s2,   bf256_mul_base(apply_frob(D2[u]),    T.beta[u]));
            c_in = bf256_add(c_in, bf256_mul_base(apply_frob(D_tot[u]), T.beta[u]));
        }
        bf256_t s1 = bf256_add(c_in, s0);
        tr->wsc_s0[0] = s0; tr->wsc_s2[0] = s2;
        bf256_t msg[3] = { s0, s1, s2 }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        bf256_t z0 = mithril_fs_squeeze_fe(&fs, 300u); z_open[0] = z0;

        /* Allocate ONLY HALF-LENGTH folded tables T'[n_outer/2], E'[n_outer/2]! */
        uint32_t half0 = n_outer >> 1;
        for (int m = 0; m < 3; m++) {
            T_cur[m] = (bf256_t *)malloc((size_t)half0 * sizeof(bf256_t));
            E_cur[m] = (bf256_t *)malloc((size_t)half0 * sizeof(bf256_t));
            T_row[m] = (bf256_t *)malloc((size_t)n_k * sizeof(bf256_t));
        }
        /* Immediate in-register endpoint folding (preserves exact composition order: Phi BEFORE mul by z0!) */
        for (uint32_t H = 0; H < n_hh; H++) {
            bf256_t ehz = eq_hh_z[H], ehr = eq_hh_r[H];
            for (int m = 0; m < 3; m++) {
                const uint8_t *pb = (const uint8_t *)polys[m];
                for (int st = 0; st < 4; st++) {
                    int s = 4 * m + st;
                    for (int c = 0; c < 64; c++) {
                        for (int bp = 0; bp < 4; bp++) {
                            int be = 2 * bp, bo = 2 * bp + 1;
                            uint32_t p_idx = (H << 10) | ((uint32_t)st << 8) | ((uint32_t)c << 2) | (uint32_t)bp;
                            uint32_t ve = p_idx << 1, vo = ve | 1u;
                            const uint8_t *pwe = pb + (size_t)ve * 16u, *pwo = pb + (size_t)vo * 16u;
                            bf128_t te = bf128_zero(), td = bf128_zero();
                            for (int bi = 0; bi < 16; bi++) {
                                te = bf128_add(te, beta_byte[bi][pwe[bi]]);
                                td = bf128_add(td, beta_byte[bi][pwe[bi] ^ pwo[bi]]);
                            }
                            T_cur[m][p_idx] = bf256_add(bf256_from_base(te), bf256_mul_base(z0, td));

                            bf256_t raw_e = bf256_add(bf256_mul(az_scb[s][c][be], ehz, tau), bf256_mul(ar_scb[s][c][be], ehr, tau));
                            bf256_t raw_o = bf256_add(bf256_mul(az_scb[s][c][bo], ehz, tau), bf256_mul(ar_scb[s][c][bo], ehr, tau));
                            bf256_t fe = apply_frob(raw_e);
                            bf256_t fd = apply_frob(bf256_add(raw_e, raw_o));
                            E_cur[m][p_idx] = bf256_add(fe, bf256_mul(z0, fd, tau));
                        }
                    }
                }
            }
        }
        cur_n = half0;
        wsc_start_rd = 1;
    } else {
        /* Baseline O2: full-length T_cur[n_outer], E_cur[n_outer] */
        for (int m = 0; m < 3; m++) {
            T_cur[m] = (bf256_t *)malloc((size_t)n_outer * sizeof(bf256_t));
            E_cur[m] = (bf256_t *)malloc((size_t)n_outer * sizeof(bf256_t));
            T_row[m] = (bf256_t *)malloc((size_t)n_k * sizeof(bf256_t));
        }
        for (uint32_t H = 0; H < n_hh; H++) {
            bf256_t ehz = eq_hh_z[H], ehr = eq_hh_r[H];
            for (int m = 0; m < 3; m++) {
                const uint8_t *pb = (const uint8_t *)polys[m];
                for (int st = 0; st < 4; st++) {
                    int s = 4 * m + st;
                    for (int c = 0; c < 64; c++) {
                        for (int b = 0; b < 8; b++) {
                            uint32_t v = (H << 11) | ((uint32_t)st << 9) | ((uint32_t)c << 3) | (uint32_t)b;
                            const uint8_t *pw = pb + (size_t)v * 16u;
                            bf128_t tv = bf128_zero();
                            for (int bi = 0; bi < 16; bi++) tv = bf128_add(tv, beta_byte[bi][pw[bi]]);
                            T_cur[m][v] = bf256_from_base(tv);
                            bf256_t raw_e = bf256_add(bf256_mul(az_scb[s][c][b], ehz, tau), bf256_mul(ar_scb[s][c][b], ehr, tau));
                            E_cur[m][v] = apply_frob(raw_e);
                        }
                    }
                }
            }
        }
    }
    free(eq_hh_z); free(eq_hh_r);
    for (int m = 0; m < 3; m++) free(polys[m]);

    /* WSC: remaining rounds (wsc_start_rd .. log_outer-1) */
    for (int rd = wsc_start_rd; rd < log_outer; rd++) {
        uint32_t half = cur_n >> 1;
        bf256_t s0 = bf256_zero(), s1 = bf256_zero(), s2 = bf256_zero();
        for (int m = 0; m < 3; m++) {
            for (uint32_t i = 0; i < half; i++) {
                bf256_t t0=T_cur[m][2u*i], t1=T_cur[m][2u*i+1u], e0=E_cur[m][2u*i], e1=E_cur[m][2u*i+1u];
                s0 = bf256_add(s0, bf256_mul(t0, e0, tau));
                s1 = bf256_add(s1, bf256_mul(t1, e1, tau));
                s2 = bf256_add(s2, bf256_mul(bf256_add(t0, t1), bf256_add(e0, e1), tau));
            }
        }
        tr->wsc_s0[rd] = s0; tr->wsc_s2[rd] = s2;
        bf256_t msg[3] = { s0, s1, s2 }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        bf256_t z = mithril_fs_squeeze_fe(&fs, 300u + (uint32_t)rd); z_open[rd] = z;
        for (int m = 0; m < 3; m++) {
            for (uint32_t i = 0; i < half; i++) {
                bf256_t t0=T_cur[m][2u*i], t1=T_cur[m][2u*i+1u], e0=E_cur[m][2u*i], e1=E_cur[m][2u*i+1u];
                T_cur[m][i] = bf256_add(t0, bf256_mul(z, bf256_add(t0, t1), tau));
                E_cur[m][i] = bf256_add(e0, bf256_mul(z, bf256_add(e0, e1), tau));
            }
            if (rd + 1 == 3) memcpy(T_row[m], T_cur[m], (size_t)n_k * sizeof(bf256_t));
        }
        cur_n = half;
    }
    for (int m = 0; m < 3; m++) { tr->t_claim[m] = T_cur[m][0]; free(T_cur[m]); free(E_cur[m]); }
    mithril_fs_absorb(&fs, tr->t_claim, 3u * 32u);
    if (tm) tm->ms_stage4_o1_o2_wsc = pro1_now_ms() - t_s4_0;

    /* ==================== STAGE 5 (IDENTICAL TO BASELINE) ==================== */
    bf256_t lam_f = mithril_fs_squeeze_fe(&fs, 400), lam2_f = bf256_sq(lam_f, tau);
    bf256_t *eq_col = (bf256_t *)malloc((size_t)n_k * sizeof(bf256_t));
    host_build_eq_lsb(z_open + 3, (int)log_k, eq_col, tau);

    bf256_t *Tf = (bf256_t *)malloc((size_t)n_k * sizeof(bf256_t));
    bf256_t *Ef = (bf256_t *)malloc((size_t)n_k * sizeof(bf256_t));
    for (uint32_t i = 0; i < n_k; i++) {
        Tf[i] = bf256_add(T_row[0][i], bf256_add(bf256_mul(lam_f, T_row[1][i], tau), bf256_mul(lam2_f, T_row[2][i], tau)));
        Ef[i] = eq_col[i];
    }
    free(eq_col);
    for (int m = 0; m < 3; m++) free(T_row[m]);

    auto get_tw_e = [&](int stage_i, uint32_t pair_idx) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int m_bit = stage_i + 1; m_bit < (int)log_rs; m_bit++)
            if ((pair_idx >> (m_bit - stage_i - 1)) & 1u) acc = bf128_add(acc, T.wb_e[stage_i][m_bit]);
        return acc;
    };

    bf256_t *F_buf[16];
    for (int i = 0; i <= r_stop; i++) F_buf[i] = (bf256_t *)malloc((size_t)(n_rs >> i) * sizeof(bf256_t));
    for (uint32_t cid = 0; cid < 4u; cid++) {
        bf256_t *F = F_buf[0] + (size_t)cid * n_k;
        memcpy(F, Tf, (size_t)n_k * sizeof(bf256_t));
        uint32_t x_coset = cid * n_k;
        for (int i = (int)log_k - 1; i >= 0; i--) {
            uint32_t half = 1u << i, stride = half << 1;
            for (uint32_t blk = 0; blk < n_k; blk += stride) {
                bf128_t tw = get_tw_e(i, (x_coset | blk) >> (i + 1));
                for (uint32_t j = 0; j < half; j++) {
                    bf256_t u = F[blk + j], v = F[blk + j + half];
                    bf256_t a = bf256_add(u, bf256_mul_base(v, tw));
                    F[blk + j] = a; F[blk + j + half] = bf256_add(a, v);
                }
            }
        }
    }

    uint8_t (*fri_trees[4])[32] = {NULL, NULL, NULL, NULL};
    uint32_t fcur = n_k; int fri_r = 0;
    for (int i = 0; i < (int)log_k; i++) {
        if (i < r_stop && fri_r < n_fri_trees && i == fri_commit_round[fri_r]) {
            uint32_t nl = fri_tree_leaves[fri_r];
            int a = fri_arity[fri_r];
            fri_trees[fri_r] = (uint8_t (*)[32])malloc((size_t)(2u * nl) * 32u);
            for (uint32_t l = 0; l < nl; l++)
                mithril_b3_hash_fri_group(F_buf[i] + (size_t)l * (size_t)a, a, fri_trees[fri_r][nl + l]);
            for (uint32_t lvl = nl >> 1; lvl >= 1u; lvl >>= 1)
                for (uint32_t k = 0; k < lvl; k++)
                    mithril_b3_hash_parent(fri_trees[fri_r][2u*(lvl+k)], fri_trees[fri_r][2u*(lvl+k)+1u], fri_trees[fri_r][lvl+k]);
            memcpy(tr->fri_roots[fri_r], fri_trees[fri_r][1], 32);
            mithril_fs_absorb(&fs, tr->fri_roots[fri_r], 32);
            fri_r++;
        }
        uint32_t half = fcur >> 1;
        bf256_t s0 = bf256_zero(), s1 = bf256_zero(), s2 = bf256_zero();
        for (uint32_t k = 0; k < half; k++) {
            bf256_t t0=Tf[2u*k], t1=Tf[2u*k+1u], e0=Ef[2u*k], e1=Ef[2u*k+1u];
            s0 = bf256_add(s0, bf256_mul(t0, e0, tau));
            s1 = bf256_add(s1, bf256_mul(t1, e1, tau));
            s2 = bf256_add(s2, bf256_mul(bf256_add(t0, t1), bf256_add(e0, e1), tau));
        }
        tr->fsc_s0[i] = s0; tr->fsc_s2[i] = s2;
        bf256_t msg[3] = { s0, s1, s2 }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        bf256_t zi = mithril_fs_squeeze_fe(&fs, 500u + (uint32_t)i);

        if (i < r_stop) {
            uint32_t fnout = n_rs >> (i + 1);
            for (uint32_t m = 0; m < fnout; m++)
                F_buf[i + 1][m] = mithril_fri_fold_pair(F_buf[i][2u*m], F_buf[i][2u*m + 1u], get_tw_e(i, m), zi, tau);
        }
        for (uint32_t k = 0; k < half; k++) {
            bf256_t t0=Tf[2u*k], t1=Tf[2u*k+1u], e0=Ef[2u*k], e1=Ef[2u*k+1u];
            Tf[k] = bf256_add(t0, bf256_mul(zi, bf256_add(t0, t1), tau));
            Ef[k] = bf256_add(e0, bf256_mul(zi, bf256_add(e0, e1), tau));
        }
        fcur = half;
        if (i + 1 == r_stop) {
            memcpy(tr->a_final, Tf, (size_t)k_final * sizeof(bf256_t));
            mithril_fs_absorb(&fs, tr->a_final, (size_t)k_final * 32u);
        }
    }
    free(Tf); free(Ef);

    tr->pow_nonce = 0ULL;
    if (pow_bits > 0) {
        uint64_t mask = (pow_bits >= 64) ? ~0ULL : ((1ULL << pow_bits) - 1ULL);
        for (uint64_t nonce = 0; ; nonce++) {
            uint8_t blk[64]; memset(blk, 0, 64);
            memcpy(blk, fs.st, 32); memcpy(blk + 32, &nonce, 8); blk[40] = 0x80u;
            uint8_t p[64]; mithril_grostl_p512_rounds(blk, NULL, NULL, p);
            uint8_t dig[8]; for (int j = 0; j < 8; j++) dig[j] = p[j] ^ blk[j];
            uint64_t h0 = 0; memcpy(&h0, dig, 8);
            if ((h0 & mask) == 0ULL) { tr->pow_nonce = nonce; break; }
        }
        mithril_fs_absorb(&fs, &tr->pow_nonce, sizeof(uint64_t));
    }

    /* Lossless wire serialization */
    host_w_t w = { wire_out, wire_cap, 0, 0 };
    hw_put(&w, &tr->hdr, sizeof(tr->hdr));
    hw_put(&w, &tr->pow_nonce, 8);
    hw_put(&w, tr->zc_q0, (size_t)log_zc * 32u);
    hw_put(&w, tr->zc_qinf, (size_t)log_zc * 32u);
    hw_put(&w, tr->U_claim, 10u * 32u);
    int n_rs_data = (rs_mode == 4) ? 7 : 13;
    hw_put(&w, tr->rs_data, (size_t)n_rs_data * 32u);
    hw_put(&w, tr->wsc_s0, (size_t)log_outer * 32u);
    hw_put(&w, tr->wsc_s2, (size_t)log_outer * 32u);
    hw_put(&w, tr->t_claim, 3u * 32u);
    hw_put(&w, tr->fsc_s0, (size_t)log_k * 32u);
    hw_put(&w, tr->fsc_s2, (size_t)log_k * 32u);
    hw_put(&w, tr->commit_root, 32u);
    for (int fr = 0; fr < n_fri_trees; fr++) hw_put(&w, tr->fri_roots[fr], 32u);
    hw_put(&w, tr->a_final, (size_t)k_final * 32u);

    uint32_t raw_q[256], u0[256];
    for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = mithril_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (n_leaves0 - 1u);
    uint32_t nu0 = vref_dedup_sort(raw_q, n_queries, u0);

    for (uint32_t i = 0; i < nu0; i++) hw_put(&w, leaves0 + (size_t)u0[i] * 768u, 768u);
    host_mp_encode(u0, nu0, (int)log_rs - 1, tree0, n_leaves0, &w);

    uint32_t prev_pos[256], n_prev = nu0;
    memcpy(prev_pos, u0, (size_t)n_prev * sizeof(uint32_t));
    for (int fr = 0; fr < n_fri_trees; fr++) {
        int a = fri_arity[fr], la = (a == 8) ? 3 : (a == 4) ? 2 : 1;
        int f_rd0 = fri_commit_round[fr];
        uint32_t grp_raw[256], grp_u[256];
        for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> la;
        uint32_t ng = vref_dedup_sort(grp_raw, (int)n_prev, grp_u);
        for (uint32_t gi = 0; gi < ng; gi++) {
            uint32_t g = grp_u[gi]; uint8_t known = 0;
            for (uint32_t i = 0; i < n_prev; i++)
                if ((prev_pos[i] >> la) == g) known |= (uint8_t)(1u << (prev_pos[i] & (uint32_t)(a - 1)));
            for (int s = 0; s < a; s++) if (!((known >> s) & 1u))
                hw_put(&w, &F_buf[f_rd0][g * (uint32_t)a + (uint32_t)s], 32u);
        }
        host_mp_encode(grp_u, ng, fri_tree_depth[fr], fri_trees[fr], fri_tree_leaves[fr], &w);
        memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
    }

    for (int i = 0; i <= r_stop; i++) free(F_buf[i]);
    for (int fr = 0; fr < n_fri_trees; fr++) if (fri_trees[fr]) free(fri_trees[fr]);
    free(tree0); free(leaves0); rs32_tables_free(&T);
    if (tm) tm->ms_total = pro1_now_ms() - t_start;
    return w.err ? 0 : w.pos;
}

#endif /* MITHRIL_RS32_PRO1_CONTRACTIONS_CUH */
