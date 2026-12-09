#ifndef MITHRIL_RS32_PROVER_HOST_CUH
#define MITHRIL_RS32_PROVER_HOST_CUH

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include "mithril_config.h"
#include "bf_arith.cuh"
#include "rs32_commit.cuh"
#include "rs32_stages345.cuh"
#include "rs32_verifier_scalar.cuh"

/* ============================================================================
 * Complete Host-Emulated RS32 Prover & Lossless Wire Serializer (CUDA Codebase)
 *
 * Uses the CUDA codebase's dual __host__ __device__ arithmetic primitives
 * (bf128_mul_karatsuba, bf256_mul, bf32_bfly, mithril_grostl_mmo_witness,
 * mithril_b3_hash_768, mithril_b3_hash_parent, mithril_fs_*,
 * mithril_fri_fold_pair, mithril_b3_hash_fri_group) to execute ALL 5 STAGES
 * (Stage 1..5) and emit the exact lossless RS32 wire proof.
 *
 * Supports:
 *   - Both witness modes: MITHRIL_WIT_DENSE_XY and MITHRIL_WIT_REGEN_XY
 *   - Both ring-switch modes: MITHRIL_RS_RADIX448 (3) and MITHRIL_RS_7ROUND (4)
 *   - Captures every intermediate message (commit_root, zc_q0, zc_qinf, U_claim,
 *     rs_data, wsc_s0/s2, t_claim, fsc_s0/s2, fri_roots, a_final, wire bytes)
 *     for stage-by-stage differential comparison against 9950X reference fixtures.
 * ============================================================================ */

typedef struct {
    vref_rs32_hdr_t hdr;
    uint8_t  commit_root[32];
    uint8_t  fri_roots[4][32];
    bf256_t  zc_q0[32];
    bf256_t  zc_qinf[32];
    bf256_t  U_claim[10];
    bf256_t  rs_data[128];
    bf256_t  wsc_s0[32];
    bf256_t  wsc_s2[32];
    bf256_t  t_claim[3];
    bf256_t  fsc_s0[32];
    bf256_t  fsc_s2[32];
    bf256_t  a_final[512];
    uint64_t pow_nonce;
} cuda_host_proof_trace_t;

typedef struct { uint8_t *buf; size_t cap, pos; int err; } host_w_t;
static inline void hw_put(host_w_t *w, const void *src, size_t n) {
    if (w->err || w->pos + n > w->cap) { w->err = 1; return; }
    memcpy(w->buf + w->pos, src, n);
    w->pos += n;
}

static inline void host_mp_encode(
    const uint32_t *u_idx, uint32_t nu, int depth,
    const uint8_t (*tree)[32], uint32_t n_leaves, host_w_t *w
) {
    uint32_t cur[256], nxt[256]; uint32_t nc = nu;
    memcpy(cur, u_idx, (size_t)nc * sizeof(uint32_t));
    uint32_t lvl_off = n_leaves;
    for (int d = 0; d < depth; d++) {
        uint32_t nn = 0;
        for (uint32_t i = 0; i < nc; ) {
            uint32_t idx = cur[i], sib = idx ^ 1u;
            if (i + 1u < nc && cur[i + 1u] == sib) { i += 2u; }
            else { hw_put(w, tree[lvl_off + sib], 32); i += 1u; }
            nxt[nn++] = idx >> 1;
        }
        memcpy(cur, nxt, (size_t)nn * sizeof(uint32_t));
        nc = nn; lvl_off >>= 1;
    }
}

static inline void host_build_eq_lsb(const bf256_t *z, int n, bf256_t *out, bf128_t tau) {
    out[0] = bf256_one();
    for (int i = 0; i < n; i++) {
        uint32_t half = 1u << i;
        bf256_t zi = z[i], z1 = bf256_add(bf256_one(), zi);
        for (uint32_t j = 0; j < half; j++) {
            bf256_t v = out[j];
            out[j]        = bf256_mul(v, z1, tau);
            out[j + half] = bf256_mul(v, zi, tau);
        }
    }
}

/* Complete host-emulated RS32 prover (uses CUDA codebase Karatsuba/BF32/BLAKE3/Grøstl).
 * Returns exact wire length on success, 0 on error. */
static size_t rs32_host_prove_complete(
    const uint8_t *inputs, /* n_hashes * 64 B */
    uint32_t log_n,        /* 13 (8K) */
    int rs_mode,           /* 3 = Radix448, 4 = 7-Round */
    mithril_witness_mode_t wit_mode,
    int n_queries,
    int pow_bits,
    cuda_host_proof_trace_t *tr,
    uint8_t *wire_out, size_t wire_cap
) {
    const uint32_t n_hashes = 1u << log_n;
    const uint32_t log_k    = log_n + 1u;
    const uint32_t log_rs   = log_n + 3u;
    const uint32_t n_k      = 1u << log_k;
    const uint32_t n_rs     = 1u << log_rs;
    const uint32_t n_leaves0 = n_rs >> 1;
    const uint32_t log_hh   = log_n - 7u;
    const uint32_t n_hh     = 1u << log_hh;
    const int log_zc        = 6 + 7 + (int)log_hh;
    const int log_outer     = 11 + (int)log_hh;
    const uint32_t n_outer  = 1u << log_outer;

    /* FRI schedule */
    int n_fri_trees = 2, fri_arity[3] = {8, 8, 1}, r_stop = 7;
    uint32_t k_final = 128u;
    if (log_n == 14u)      { n_fri_trees = 2; fri_arity[0]=8; fri_arity[1]=4; fri_arity[2]=1; r_stop=6;  k_final=512u; }
    else if (log_n == 16u) { n_fri_trees = 3; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=2; r_stop=8;  k_final=512u; }
    else if (log_n == 18u) { n_fri_trees = 3; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=8; r_stop=10; k_final=512u; }

    int fri_commit_round[4], fri_tree_depth[4];
    uint32_t fri_tree_leaves[4];
    {
        int cur_rd = 1;
        for (int fr = 0; fr < n_fri_trees; fr++) {
            int a = fri_arity[fr], log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
            fri_commit_round[fr] = cur_rd;
            fri_tree_depth[fr]   = (int)log_rs - cur_rd - log_a;
            fri_tree_leaves[fr]  = 1u << fri_tree_depth[fr];
            cur_rd += log_a;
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

    bf128_t tau = bf128_find_tau();
    rs32_tables_t T;
    if (!rs32_tables_init(&T, log_k, log_rs)) return 0;

    /* ==================== STAGE 1: GRØSTL-P512 MMO WITNESS + BIT-TRANSPOSE ==================== */
    uint8_t *X_dense = (wit_mode == MITHRIL_WIT_DENSE_XY) ? (uint8_t *)malloc((size_t)n_hashes * 640u) : NULL;
    uint8_t *Y_dense = (wit_mode == MITHRIL_WIT_DENSE_XY) ? (uint8_t *)malloc((size_t)n_hashes * 640u) : NULL;
    uint64_t *polys[3];
    for (int p = 0; p < 3; p++) polys[p] = (uint64_t *)calloc((size_t)n_outer * 2u, sizeof(uint64_t));

    for (uint32_t h_hi = 0; h_hi < n_hh; h_hi++) {
        uint8_t st_buf[12][128][64];
        for (uint32_t k = 0; k < 128u; k++) {
            uint32_t h = (h_hi << 7) | k;
            const uint8_t *in64 = inputs + (size_t)h * 64u;
            uint8_t X[10][64], Y[10][64], O[64];
            mithril_grostl_mmo_witness(in64, X, Y, O);
            memcpy(st_buf[0][k], in64, 64);
            for (int r = 0; r < 10; r++) memcpy(st_buf[1 + r][k], Y[r], 64);
            memcpy(st_buf[11][k], O, 64);
            if (wit_mode == MITHRIL_WIT_DENSE_XY) {
                memcpy(X_dense + (size_t)h * 640u, X, 640u);
                memcpy(Y_dense + (size_t)h * 640u, Y, 640u);
            }
        }
        for (uint32_t st_idx = 0; st_idx < 12u; st_idx++) {
            uint32_t m = st_idx >> 2, s = st_idx & 3u;
            for (uint32_t c = 0; c < 64u; c++) {
                for (uint32_t b = 0; b < 8u; b++) {
                    uint64_t mlo = 0, mhi = 0;
                    for (uint32_t t = 0; t < 64u; t++) {
                        if ((st_buf[st_idx][t][c] >> b) & 1u)      mlo |= 1ULL << t;
                        if ((st_buf[st_idx][64u + t][c] >> b) & 1u) mhi |= 1ULL << t;
                    }
                    uint32_t v = (h_hi << 11) | (s << 9) | (c << 3) | b;
                    polys[m][(size_t)v * 2u + 0u] = mlo;
                    polys[m][(size_t)v * 2u + 1u] = mhi;
                }
            }
        }
    }

    /* ==================== STAGE 2: RS32 NARROW-768B COMMITMENT + TREE0 ==================== */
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

    uint8_t (*tree0)[32] = (uint8_t (*)[32])malloc((size_t)(2u * n_leaves0) * 32u);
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
            uint8_t leaf[768]; uint8_t *dst = leaf;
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
    for (int p = 0; p < 3; p++) { free(src_lo0[p]); free(src_lo1[p]); free(src_hi0[p]); free(src_hi1[p]); }
    for (uint32_t lvl = n_leaves0 >> 1; lvl >= 1u; lvl >>= 1)
        for (uint32_t i = 0; i < lvl; i++)
            mithril_b3_hash_parent(tree0[2u * (lvl + i)], tree0[2u * (lvl + i) + 1u], tree0[lvl + i]);
    memcpy(tr->commit_root, tree0[1], 32);

    /* ==================== FIAT-SHAMIR INIT ==================== */
    mithril_fs_t fs; mithril_fs_init(&fs, "MITHRIL-RS32-V1");
    mithril_fs_absorb(&fs, &tr->hdr, sizeof(tr->hdr));
    mithril_fs_absorb(&fs, tr->commit_root, 32);

    /* ==================== STAGE 3A: TWO-CHANNEL PROJECTED-RESIDUAL ==================== */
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
    auto iota8_e = [&](uint8_t v) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int b = 0; b < 8; b++) if ((v >> b) & 1u) acc = bf128_add(acc, MITHRIL_IOTA16_BASIS[b]);
        return acc;
    };
    for (int b = 0; b < 256; b++) {
        map_x[b] = iota8_e((uint8_t)b);
        map_V[b] = bf128_add(iota8_e(sq_u8[b]), bf128_mul_karatsuba(theta, iota8_e(sr_u8[b])));
    }

    bf256_t *eq_r_hi = (bf256_t *)malloc((size_t)n_hh * sizeof(bf256_t));
    bf256_t *wh_j    = (bf256_t *)malloc((size_t)(n_hh * 10u) * sizeof(bf256_t));
    host_build_eq_lsb(r_zc + 13, (int)log_hh, eq_r_hi, tau);
    for (uint32_t H = 0; H < n_hh; H++)
        for (int r = 0; r < 10; r++) wh_j[H * 10u + (uint32_t)r] = bf256_mul(gam[r], eq_r_hi[H], tau);

    /* Materialize U_cur, V_cur for rounds 0..12: layout [10][n_hh][cur_low] (cur_low starts at 8192 = 128*64)
     * Supports BOTH DENSE_XY (reads X_dense/Y_dense) and REGEN_XY (regenerates on-the-fly from inputs)! */
    const uint32_t LOW0 = 8192u; /* 128 h_lo * 64 cells */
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
                size_t base = ((size_t)r * n_hh + H) * LOW0 + (size_t)l * 64u;
                for (int c = 0; c < 64; c++) {
                    U_cur[base + (size_t)c] = bf256_from_base(map_x[xp[r * 64 + c]]);
                    V_cur[base + (size_t)c] = bf256_from_base(map_V[yp[r * 64 + c]]);
                }
            }
        }
    }
    if (X_dense) { free(X_dense); free(Y_dense); }

    bf256_t J_arr[8192], G_arr[4096], eq_low[4096], W_l_proj[128];
    memset(J_arr, 0, sizeof(J_arr));
    uint32_t cur_low = LOW0;
    for (int rk = 0; rk < 13; rk++) {
        uint32_t nb = cur_low >> 1;
        int rem = 12 - rk, use_alt = (bf128_eq(r_zc[rk].lo, bf128_zero()) && bf128_eq(r_zc[rk].hi, bf128_zero()));
        if (rem == 0) eq_low[0] = bf256_one(); else host_build_eq_lsb(r_zc + rk + 1, rem, eq_low, tau);

        if (rk == 6) {
            /* At rk=6 (cur_low=128 over h_lo): W_l_proj[l] = J6[l] + sum_{H,r} wh_j[H,r]*U*V */
            for (uint32_t l = 0; l < 128u; l++) {
                bf256_t p6 = bf256_zero();
                for (uint32_t H = 0; H < n_hh; H++) {
                    for (int r = 0; r < 10; r++) {
                        size_t idx = ((size_t)r * n_hh + H) * cur_low + l;
                        p6 = bf256_add(p6, bf256_mul(wh_j[H * 10u + (uint32_t)r], bf256_mul(U_cur[idx], V_cur[idx], tau), tau));
                    }
                }
                W_l_proj[l] = bf256_add(J_arr[l], p6);
            }
        }

        for (uint32_t b = 0; b < nb; b++) G_arr[b] = bf256_zero();
        for (uint32_t H = 0; H < n_hh; H++) {
            for (int r = 0; r < 10; r++) {
                bf256_t w = wh_j[H * 10u + (uint32_t)r];
                size_t base = ((size_t)r * n_hh + H) * cur_low;
                for (uint32_t b = 0; b < nb; b++) {
                    bf256_t du = bf256_add(U_cur[base + 2u*b], U_cur[base + 2u*b + 1u]);
                    bf256_t dv = bf256_add(V_cur[base + 2u*b], V_cur[base + 2u*b + 1u]);
                    G_arr[b] = bf256_add(G_arr[b], bf256_mul(w, bf256_mul(du, dv, tau), tau));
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
        if (rk == 0) for (uint32_t b = 0; b < nb; b++) J_arr[b] = bf256_mul(z2_z, G_arr[b], tau);
        else for (uint32_t b = 0; b < nb; b++)
            J_arr[b] = bf256_add(bf256_add(J_arr[2u*b], bf256_mul(z, bf256_add(J_arr[2u*b], J_arr[2u*b+1u]), tau)), bf256_mul(z2_z, G_arr[b], tau));

        /* Fold U_cur, V_cur in-place along cur_low -> nb */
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

    /* ==================== STAGE 4: O1 + TRACE-DUAL RING-SWITCH + O2 + WSC ==================== */
    bf256_t eta = mithril_fs_squeeze_fe(&fs, 200);
    bf256_t ep_arr[12], epc = bf256_one();
    for (int i = 0; i < 12; i++) { ep_arr[i] = epc; epc = bf256_mul(epc, eta, tau); }
    bf256_t d_w = ep_arr[10], kap = ep_arr[11];
    bf256_t tj[10], tWj[10];
    for (int j = 0; j < 10; j++) { tj[j] = bf256_mul(d_w, gam[j], tau); tWj[j] = bf256_mul(tj[j], K_carry, tau); }

    bf128_t b1_sq[8], b1_sr[8], omega_tilde[8], b2_sr[8];
    for (int b = 0; b < 8; b++) {
        b1_sq[b] = iota8_e(sq_u8[1u << b]);
        b1_sr[b] = iota8_e(sr_u8[1u << b]);
        omega_tilde[b] = iota8_e(vref_aes_linear((uint8_t)(1u << b)));
        bf128_t om = omega_tilde[b]; for (int k = 0; k < 7; k++) om = bf128_sq(om);
        b2_sr[b] = om;
    }
    bf128_t a5_sr = iota8_e(sr_u8[0xA5]);

    bf256_t eq_c[64], W_mix[64], W_mix_sr[64];
    host_build_eq_lsb(z_zc, 6, eq_c, tau);
    static const uint8_t CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            bf256_t w1 = bf256_zero(), wsr = bf256_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t mc = CIRC[(k - i + 8) & 7];
                w1  = bf256_add(w1,  bf256_mul_base(eq_c[8 * col_dst + i], iota8_e(mc)));
                wsr = bf256_add(wsr, bf256_mul_base(eq_c[8 * col_dst + i], iota8_e(sr_u8[mc])));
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
        for (int col = 0; col < 8; col++) {
            uint8_t rc = (uint8_t)((col << 4) ^ j);
            rcpsr = bf256_add(rcpsr, bf256_mul_base(eq_c[8 * col], iota8_e(sr_u8[rc])));
        }
        if (j > 0) rcpsr = bf256_add(rcpsr, bf256_from_base(a5_sr));
        w_pub_unsc = bf256_add(w_pub_unsc, bf256_mul(bf256_mul_base(gam[j], theta), rcpsr, tau));
    }

    /* O1: d_part[0..127] */
    bf256_t d_part[128];
    bf256_t dK = bf256_mul(d_w, K_carry, tau);
    for (int u = 0; u < 128; u++) d_part[u] = bf256_mul(dK, bf256_add(W_l_proj[u], w_pub_unsc), tau);
    for (uint32_t H = 0; H < n_hh; H++) {
        bf256_t eh = eq_hh_z[H];
        for (int m = 0; m < 3; m++) {
            for (int st = 0; st < 4; st++) {
                int s = 4 * m + st;
                for (int c = 0; c < 64; c++) {
                    for (int b = 0; b < 8; b++) {
                        uint32_t v = (H << 11) | ((uint32_t)st << 9) | ((uint32_t)c << 3) | (uint32_t)b;
                        uint64_t lo = polys[m][(size_t)v * 2u + 0u], hi = polys[m][(size_t)v * 2u + 1u];
                        if ((lo | hi) == 0ULL) continue;
                        bf256_t wt = bf256_mul(az_scb[s][c][b], eh, tau);
                        for (int u = 0; u < 64; u++) {
                            if ((lo >> u) & 1ULL) d_part[u]      = bf256_add(d_part[u], wt);
                            if ((hi >> u) & 1ULL) d_part[64 + u] = bf256_add(d_part[64 + u], wt);
                        }
                    }
                }
            }
        }
    }

    /* Trace-dual basis of T.beta */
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

    /* Trace-dual Ring-Switch (rs_mode = 3 Radix448 or 4 = 7-Round) */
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

    /* Build O2 Frobenius Byte-LUT: phi(x) = sum_{step=0..127} M_k[127 - step] * sigma^{129 + step}(x) */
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

    /* O2: populate T_cur[3][n_outer] and E_cur[3][n_outer] */
    bf128_t beta_byte[16][256];
    for (int bi = 0; bi < 16; bi++) {
        beta_byte[bi][0] = bf128_zero();
        for (int v = 1; v < 256; v++) {
            int lsb = __builtin_ctz(v);
            beta_byte[bi][v] = bf128_add(beta_byte[bi][v ^ (1 << lsb)], T.beta[bi * 8 + lsb]);
        }
    }
    bf256_t *T_cur[3], *E_cur[3], *T_row[3];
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
    free(eq_hh_z); free(eq_hh_r);
    for (int m = 0; m < 3; m++) free(polys[m]);

    /* WSC: log_outer rounds */
    bf256_t z_open[32];
    uint32_t cur_n = n_outer;
    for (int rd = 0; rd < log_outer; rd++) {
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

    /* ==================== STAGE 5: F0 NTT + FSC + GROUPED FRI + LOSSLESS WIRE ==================== */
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

    /* Helper: tw_e[stage][pair] */
    auto get_tw_e = [&](int stage_i, uint32_t pair_idx) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int m_bit = stage_i + 1; m_bit < (int)log_rs; m_bit++)
            if ((pair_idx >> (m_bit - stage_i - 1)) & 1u) acc = bf128_add(acc, T.wb_e[stage_i][m_bit]);
        return acc;
    };

    /* Allocate F_buf[0..r_stop] and compute F0 NTT */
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

    /* PoW (0 for diagnostic) */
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

    /* Query sampling + exact lossless wire serialization */
    uint32_t raw_q[256], u0[256];
    for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = mithril_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (n_leaves0 - 1u);
    uint32_t nu0 = vref_dedup_sort(raw_q, n_queries, u0);

    host_w_t w = { wire_out, wire_cap, 0, 0 };
    hw_put(&w, &tr->hdr, sizeof(tr->hdr));
    hw_put(&w, &tr->pow_nonce, 8u);
    hw_put(&w, tr->zc_q0, (size_t)log_zc * 32u);
    hw_put(&w, tr->zc_qinf, (size_t)log_zc * 32u);
    hw_put(&w, tr->U_claim, 10u * 32u);
    hw_put(&w, tr->rs_data, (size_t)vref_rs_n_scalars(rs_mode) * 32u);
    hw_put(&w, tr->wsc_s0, (size_t)log_outer * 32u);
    hw_put(&w, tr->wsc_s2, (size_t)log_outer * 32u);
    hw_put(&w, tr->t_claim, 3u * 32u);
    hw_put(&w, tr->fsc_s0, (size_t)log_k * 32u);
    hw_put(&w, tr->fsc_s2, (size_t)log_k * 32u);
    hw_put(&w, tr->commit_root, 32u);
    hw_put(&w, tr->fri_roots, (size_t)n_fri_trees * 32u);
    hw_put(&w, tr->a_final, (size_t)k_final * 32u);

    /* Unique 768 B leaf0 openings + tree0 deduplicated multiproof */
    for (uint32_t i = 0; i < nu0; i++) {
        uint8_t leaf[768]; uint8_t *dst = leaf;
        uint32_t qidx = u0[i];
        for (int p = 0; p < 3; p++) {
            for (uint32_t s = 0; s < 2u; s++) {
                uint32_t pt = 2u * qidx + s;
                memcpy(dst +  0, all_lo0[p] + (size_t)pt * 32u, 32);
                memcpy(dst + 32, all_lo1[p] + (size_t)pt * 32u, 32);
                memcpy(dst + 64, all_hi0[p] + (size_t)pt * 32u, 32);
                memcpy(dst + 96, all_hi1[p] + (size_t)pt * 32u, 32);
                dst += 128;
            }
        }
        hw_put(&w, leaf, 768u);
    }
    host_mp_encode(u0, nu0, (int)log_rs - 1, tree0, n_leaves0, &w);

    /* Grouped FRI openings (inherited-slot elision) + deduplicated FRI multiproofs */
    uint32_t prev_pos[256], n_prev = nu0;
    memcpy(prev_pos, u0, (size_t)n_prev * sizeof(uint32_t));
    for (int fr = 0; fr < n_fri_trees; fr++) {
        int a = fri_arity[fr], log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
        int f_rd = fri_commit_round[fr];
        uint32_t grp_raw[256], grp_u[256];
        for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> log_a;
        uint32_t ng = vref_dedup_sort(grp_raw, (int)n_prev, grp_u);
        for (uint32_t gi = 0; gi < ng; gi++) {
            uint32_t g = grp_u[gi]; uint8_t known = 0;
            for (uint32_t i = 0; i < n_prev; i++)
                if ((prev_pos[i] >> log_a) == g) known |= (uint8_t)(1u << (prev_pos[i] & (uint32_t)(a - 1)));
            for (int s = 0; s < a; s++)
                if (!((known >> s) & 1u)) hw_put(&w, &F_buf[f_rd][(size_t)g * (size_t)a + (size_t)s], 32u);
        }
        host_mp_encode(grp_u, ng, fri_tree_depth[fr], fri_trees[fr], fri_tree_leaves[fr], &w);
        memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
    }

    for (int p = 0; p < 3; p++) { free(all_lo0[p]); free(all_lo1[p]); free(all_hi0[p]); free(all_hi1[p]); }
    free(tree0);
    for (int i = 0; i <= r_stop; i++) free(F_buf[i]);
    for (int fr = 0; fr < n_fri_trees; fr++) free(fri_trees[fr]);
    rs32_tables_free(&T);
    return w.err ? 0 : w.pos;
}

#endif /* MITHRIL_RS32_PROVER_HOST_CUH */
