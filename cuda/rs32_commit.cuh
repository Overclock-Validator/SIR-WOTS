#ifndef MITHRIL_RS32_COMMIT_CUH
#define MITHRIL_RS32_COMMIT_CUH

#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include "mithril_config.h"
#include "bf_arith.cuh"

/* ============================================================================
 * Shared Host/Device Stage 1 (Grøstl-P512 MMO Witness) & Stage 2 (RS32 Narrow
 * 768 B Commitment) Reference + CUDA Kernels
 *
 * Matches poh-wots-pq/experiments/mithril_rs32.c bit-for-bit across all scales
 * (8K RS16, 16K RS17, 64K RS19, 262K RS21, 1M RS23).
 * ============================================================================ */

/* Exact Grøstl-P512 MMO witness generator matching grostl_p1_engine.c lines 255-288:
 *   X_out[r] = state after AddRoundConstant
 *   Y_out[r] = multiplicative inverse bf8_inv(X_out[r]) in GF(2^8) (BEFORE affine 0x63!)
 *   O_out    = P_512(in64) ^ in64  (MMO!) */
M_HD void mithril_grostl_mmo_witness(
    const uint8_t in64[64],
    uint8_t X_out[10][64],
    uint8_t Y_out[10][64],
    uint8_t O_out[64]
) {
    static const uint8_t CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
    uint8_t st[64];
    for (int i = 0; i < 64; i++) st[i] = in64[i];
    for (int r = 0; r < 10; r++) {
        for (int c = 0; c < 8; c++) st[c * 8 + 0] ^= (uint8_t)((c << 4) ^ r);
        if (X_out) { for (int i = 0; i < 64; i++) X_out[r][i] = st[i]; }
        uint8_t sb[64];
        for (int i = 0; i < 64; i++) {
            uint8_t y = bf8_inv(st[i]);
            if (Y_out) Y_out[r][i] = y;
            sb[i] = y ^ (uint8_t)((y << 1) | (y >> 7))
                      ^ (uint8_t)((y << 2) | (y >> 6))
                      ^ (uint8_t)((y << 3) | (y >> 5))
                      ^ (uint8_t)((y << 4) | (y >> 4))
                      ^ 0x63u;
        }
        uint8_t sh[64];
        for (int c = 0; c < 8; c++)
            for (int row = 0; row < 8; row++)
                sh[c * 8 + row] = sb[((c + row) & 7) * 8 + row];
        for (int c = 0; c < 8; c++) {
            for (int row = 0; row < 8; row++) {
                uint8_t acc = 0;
                for (int k = 0; k < 8; k++) acc ^= bf8_mul(CIRC[(k - row) & 7], sh[c * 8 + k]);
                st[c * 8 + row] = acc;
            }
        }
    }
    if (O_out) { for (int i = 0; i < 64; i++) O_out[i] = st[i] ^ in64[i]; }
}

/* Host algebra table container for exact RS32 basis & novel-basis twiddles */
typedef struct {
    uint32_t log_k;
    uint32_t log_rs;
    uint16_t mu16;
    bf128_t  b32_mu;
    bf128_t  b32_u;
    bf128_t  beta[128];
    bf128_t  b32_ebasis[128];
    uint8_t  gbeta_to_blimb[16][256][16];
    uint16_t wb_lo[24][24];
    uint16_t wb_hi[24][24];
    bf128_t  wb_e[24][24];
    uint32_t *tw_b32[24]; /* packed c16 | (e16 << 16) for each stage i=0..log_rs-1 */
} rs32_tables_t;

static inline bf128_t rs32_iota16(uint16_t w) {
    bf128_t r = bf128_zero();
    for (int b = 0; b < 16; b++) if ((w >> b) & 1u) r = bf128_add(r, MITHRIL_IOTA16_BASIS[b]);
    return r;
}

static inline void rs32_bf128_to_u64x2(bf128_t a, uint64_t out[2]) {
    out[0] = (uint64_t)a.w[0] | ((uint64_t)a.w[1] << 32);
    out[1] = (uint64_t)a.w[2] | ((uint64_t)a.w[3] << 32);
}

static inline bf128_t rs32_u64x2_to_bf128(const uint64_t in[2]) {
    bf128_t a = {{ (uint32_t)in[0], (uint32_t)(in[0]>>32), (uint32_t)in[1], (uint32_t)(in[1]>>32) }};
    return a;
}

static int rs32_gf2_invert_128(const uint64_t in_cols[128][2], uint64_t out_cols[128][2]) {
    uint64_t M[128][2], Inv[128][2];
    memset(M, 0, sizeof(M)); memset(Inv, 0, sizeof(Inv));
    for (int r = 0; r < 128; r++) {
        Inv[r][r >> 6] = 1ULL << (r & 63);
        for (int c = 0; c < 128; c++)
            if ((in_cols[c][r >> 6] >> (r & 63)) & 1ULL) M[r][c >> 6] |= 1ULL << (c & 63);
    }
    for (int col = 0; col < 128; col++) {
        int piv = -1;
        for (int r = col; r < 128; r++) if ((M[r][col >> 6] >> (col & 63)) & 1ULL) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) {
            uint64_t t0=M[col][0],t1=M[col][1]; M[col][0]=M[piv][0]; M[col][1]=M[piv][1]; M[piv][0]=t0; M[piv][1]=t1;
            t0=Inv[col][0]; t1=Inv[col][1]; Inv[col][0]=Inv[piv][0]; Inv[col][1]=Inv[piv][1]; Inv[piv][0]=t0; Inv[piv][1]=t1;
        }
        for (int r = 0; r < 128; r++) if (r != col && ((M[r][col >> 6] >> (col & 63)) & 1ULL)) {
            M[r][0]^=M[col][0]; M[r][1]^=M[col][1]; Inv[r][0]^=Inv[col][0]; Inv[r][1]^=Inv[col][1];
        }
    }
    memset(out_cols, 0, 128 * 2 * sizeof(uint64_t));
    for (int c = 0; c < 128; c++)
        for (int r = 0; r < 128; r++)
            if ((Inv[r][c >> 6] >> (c & 63)) & 1ULL) out_cols[c][r >> 6] |= 1ULL << (r & 63);
    return 1;
}

static int rs32_solve_as(bf128_t rhs, bf128_t *u_out) {
    uint64_t M[128][2]; uint8_t b[128]; memset(M, 0, sizeof(M));
    uint64_t rv[2]; rs32_bf128_to_u64x2(rhs, rv);
    for (int r = 0; r < 128; r++) b[r] = (uint8_t)((rv[r >> 6] >> (r & 63)) & 1ULL);
    for (int c = 0; c < 128; c++) {
        bf128_t e = bf128_zero(); e.w[c >> 5] = 1u << (c & 31);
        bf128_t y = bf128_add(bf128_sq(e), e);
        uint64_t yv[2]; rs32_bf128_to_u64x2(y, yv);
        for (int r = 0; r < 128; r++) if ((yv[r >> 6] >> (r & 63)) & 1ULL) M[r][c >> 6] |= 1ULL << (c & 63);
    }
    int piv_row[128]; for (int i = 0; i < 128; i++) piv_row[i] = -1;
    int rcur = 0;
    for (int col = 0; col < 128 && rcur < 128; col++) {
        int p = -1;
        for (int r = rcur; r < 128; r++) if ((M[r][col >> 6] >> (col & 63)) & 1ULL) { p = r; break; }
        if (p < 0) continue;
        if (p != rcur) {
            uint64_t t0=M[rcur][0],t1=M[rcur][1]; M[rcur][0]=M[p][0]; M[rcur][1]=M[p][1]; M[p][0]=t0; M[p][1]=t1;
            uint8_t tb=b[rcur]; b[rcur]=b[p]; b[p]=tb;
        }
        for (int r = 0; r < 128; r++) if (r != rcur && ((M[r][col >> 6] >> (col & 63)) & 1ULL)) {
            M[r][0]^=M[rcur][0]; M[r][1]^=M[rcur][1]; b[r]^=b[rcur];
        }
        piv_row[col] = rcur++;
    }
    for (int r = rcur; r < 128; r++) if (b[r]) return 0;
    uint64_t xv[2] = {0, 0};
    for (int col = 0; col < 128; col++) if (piv_row[col] >= 0 && b[piv_row[col]]) xv[col >> 6] |= 1ULL << (col & 63);
    *u_out = rs32_u64x2_to_bf128(xv);
    return 1;
}

/* Exact match to mithril_rs32.c rs32_init_all_tables() */
static int rs32_tables_init(rs32_tables_t *T, uint32_t log_k, uint32_t log_rs) {
    memset(T, 0, sizeof(*T));
    T->log_k = log_k; T->log_rs = log_rs;
    for (int j = 0; j < 8; j++) {
        bf128_t gamma = bf128_zero(); gamma.w[0] = 1u << j;
        for (int b = 0; b < 16; b++) T->beta[16 * j + b] = bf128_mul_karatsuba(MITHRIL_IOTA16_BASIS[b], gamma);
    }
    static const uint16_t cands[9] = { 0x2000u, 0x0100u, 0x0200u, 0x0400u, 0x0800u, 0x1000u, 0x4000u, 0x8000u, 0x0300u };
    for (int ci = 0; ci < 9; ci++) {
        bf128_t cand = rs32_iota16(cands[ci]);
        bf128_t tr = cand, cur = cand;
        for (int k = 1; k < 16; k++) { cur = bf128_sq(cur); tr = bf128_add(tr, cur); }
        if (bf128_eq(tr, bf128_one())) { T->mu16 = cands[ci]; break; }
    }
    if (!T->mu16) return 0;
    T->b32_mu = rs32_iota16(T->mu16);
    if (!rs32_solve_as(T->b32_mu, &T->b32_u)) return 0;

    bf128_t eta[4], ebasis[128];
    eta[0] = bf128_one();
    uint64_t bcols[128][2], binv[128][2];
    int found = 0;
    for (int c1 = 1; c1 < 16 && !found; c1++)
      for (int c2 = c1 + 1; c2 < 16 && !found; c2++)
        for (int c3 = c2 + 1; c3 < 16 && !found; c3++) {
            eta[1] = bf128_zero(); eta[1].w[0] = 1u << c1;
            eta[2] = bf128_zero(); eta[2].w[0] = 1u << c2;
            eta[3] = bf128_zero(); eta[3].w[0] = 1u << c3;
            for (int r = 0; r < 4; r++) {
                for (int b = 0; b < 8; b++) {
                    ebasis[(0 + r)*8 + b]  = bf128_mul_karatsuba(eta[r], MITHRIL_IOTA16_BASIS[b]);
                    ebasis[(4 + r)*8 + b]  = bf128_mul_karatsuba(eta[r], MITHRIL_IOTA16_BASIS[8 + b]);
                    ebasis[(8 + r)*8 + b]  = bf128_mul_karatsuba(eta[r], bf128_mul_karatsuba(T->b32_u, MITHRIL_IOTA16_BASIS[b]));
                    ebasis[(12 + r)*8 + b] = bf128_mul_karatsuba(eta[r], bf128_mul_karatsuba(T->b32_u, MITHRIL_IOTA16_BASIS[8 + b]));
                }
            }
            for (int k = 0; k < 128; k++) rs32_bf128_to_u64x2(ebasis[k], bcols[k]);
            if (rs32_gf2_invert_128(bcols, binv)) found = 1;
        }
    if (!found) return 0;
    memcpy(T->b32_ebasis, ebasis, sizeof(ebasis));

    uint8_t gb_bit_to_bl[128][16];
    for (int k = 0; k < 128; k++) {
        uint64_t gbv[2], blv[2] = {0, 0}; rs32_bf128_to_u64x2(T->beta[k], gbv);
        for (int j = 0; j < 128; j++) if ((gbv[j >> 6] >> (j & 63)) & 1ULL) { blv[0]^=binv[j][0]; blv[1]^=binv[j][1]; }
        memcpy(gb_bit_to_bl[k], blv, 16);
    }
    for (int bi = 0; bi < 16; bi++) {
        for (int v = 0; v < 256; v++) {
            memset(T->gbeta_to_blimb[bi][v], 0, 16);
            for (int bit = 0; bit < 8; bit++) if ((v >> bit) & 1)
                for (int o = 0; o < 16; o++) T->gbeta_to_blimb[bi][v][o] ^= gb_bit_to_bl[bi*8 + bit][o];
        }
    }

    bf128_t v_basis[24], W[24][24];
    uint32_t d_ext = (log_rs > 16u) ? (log_rs - 16u) : 0u;
    for (uint32_t m = 0; m < 16u; m++) v_basis[m] = MITHRIL_IOTA16_BASIS[m];
    for (uint32_t m = 0; m < d_ext; m++) v_basis[16u + m] = bf128_mul_karatsuba(T->b32_u, MITHRIL_IOTA16_BASIS[m]);
    for (uint32_t m = 0; m < log_rs; m++) W[0][m] = v_basis[m];
    for (uint32_t i = 0; i < log_rs; i++) {
        bf128_t inv_w = bf128_inv(W[i][i]);
        for (uint32_t m = 0; m < log_rs; m++) {
            bf128_t val = bf128_mul_karatsuba(W[i][m], inv_w);
            T->wb_e[i][m] = val;
            uint64_t vv[2], blv[2] = {0, 0}; rs32_bf128_to_u64x2(val, vv);
            for (int j = 0; j < 128; j++) if ((vv[j >> 6] >> (j & 63)) & 1ULL) { blv[0]^=binv[j][0]; blv[1]^=binv[j][1]; }
            uint8_t blb[16]; memcpy(blb, blv, 16);
            T->wb_lo[i][m] = (uint16_t)blb[0] | ((uint16_t)blb[4] << 8);
            T->wb_hi[i][m] = (uint16_t)blb[8] | ((uint16_t)blb[12] << 8);
        }
        if (i + 1u < log_rs)
            for (uint32_t m = 0; m < log_rs; m++) W[i + 1u][m] = bf128_mul_karatsuba(W[i][m], bf128_add(W[i][m], W[i][i]));
    }
    for (uint32_t i = 0; i < log_rs; i++) {
        uint32_t cnt = 1u << (log_rs - 1u - i);
        T->tw_b32[i] = (uint32_t *)malloc((size_t)cnt * sizeof(uint32_t));
        for (uint32_t hi = 0; hi < cnt; hi++) {
            uint16_t c16 = 0, e16 = 0;
            for (uint32_t m = i + 1u; m < log_rs; m++) if ((hi >> (m - i - 1u)) & 1u) {
                c16 ^= T->wb_lo[i][m]; e16 ^= T->wb_hi[i][m];
            }
            T->tw_b32[i][hi] = (uint32_t)c16 | ((uint32_t)e16 << 16);
        }
    }
    return 1;
}

static void rs32_tables_free(rs32_tables_t *T) {
    for (uint32_t i = 0; i < T->log_rs; i++) { free(T->tw_b32[i]); T->tw_b32[i] = NULL; }
}

/* Host reference Stage 1 + Stage 2 (produces bit-exact 32B commit_root matching mithril_rs32.c!) */
static void rs32_host_commit_exact(
    const rs32_tables_t *T, const uint8_t *inputs, uint32_t n_hashes, uint8_t out_root[32]
) {
    uint32_t n_hh = n_hashes >> 7;
    uint32_t n_words = n_hashes * 16u; /* per poly */
    uint32_t n_k = 1u << T->log_k;
    uint32_t n_rs = 1u << T->log_rs;
    uint32_t n_leaves = n_rs >> 1;

    uint8_t *polys[3];
    for (int m = 0; m < 3; m++) polys[m] = (uint8_t *)calloc((size_t)n_words, 16u);

    /* Stage 1: Exact bit-transpose matching grostl_p1_engine.c p1_stage1_worker */
    for (uint32_t h_hi = 0; h_hi < n_hh; h_hi++) {
        uint8_t st_all[12][128][64];
        for (uint32_t k = 0; k < 128u; k++) {
            uint32_t h = (h_hi << 7) | k;
            memcpy(st_all[0][k], inputs + (size_t)h * 64u, 64);
            uint8_t Y[10][64], O[64];
            mithril_grostl_mmo_witness(st_all[0][k], NULL, Y, O);
            for (int r = 0; r < 10; r++) memcpy(st_all[1 + r][k], Y[r], 64);
            memcpy(st_all[11][k], O, 64);
        }
        for (int m = 0; m < 3; m++) {
            uint64_t *dst64 = (uint64_t *)polys[m];
            for (uint32_t s = 0; s < 4u; s++) {
                for (uint32_t c = 0; c < 64u; c++) {
                    for (uint32_t b = 0; b < 8u; b++) {
                        uint64_t mlo = 0, mhi = 0;
                        for (uint32_t k = 0; k < 64u; k++) {
                            if ((st_all[4*m + s][k][c] >> b) & 1u)      mlo |= 1ULL << k;
                            if ((st_all[4*m + s][64 + k][c] >> b) & 1u) mhi |= 1ULL << k;
                        }
                        uint32_t v = (h_hi << 11) | (s << 9) | (c << 3) | b;
                        dst64[(size_t)v * 2u + 0u] = mlo;
                        dst64[(size_t)v * 2u + 1u] = mhi;
                    }
                }
            }
        }
    }

    /* Stage 2A: Pack into 4 B-limb planes [3][N_K][32 B] */
    uint8_t *src_lo0[3], *src_lo1[3], *src_hi0[3], *src_hi1[3];
    uint8_t *ws_lo0[3],  *ws_lo1[3],  *ws_hi0[3],  *ws_hi1[3];
    for (int p = 0; p < 3; p++) {
        src_lo0[p] = (uint8_t *)malloc((size_t)n_k * 32u); src_lo1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
        src_hi0[p] = (uint8_t *)malloc((size_t)n_k * 32u); src_hi1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
        ws_lo0[p]  = (uint8_t *)malloc((size_t)n_k * 32u); ws_lo1[p]  = (uint8_t *)malloc((size_t)n_k * 32u);
        ws_hi0[p]  = (uint8_t *)malloc((size_t)n_k * 32u); ws_hi1[p]  = (uint8_t *)malloc((size_t)n_k * 32u);
        for (uint32_t k = 0; k < n_k; k++) {
            for (uint32_t lane = 0; lane < 8u; lane++) {
                const uint8_t *w = polys[p] + (((size_t)k << 3) | lane) * 16u;
                uint8_t bl[16] = {0};
                for (int bi = 0; bi < 16; bi++)
                    for (int o = 0; o < 16; o++) bl[o] ^= T->gbeta_to_blimb[bi][w[bi]][o];
                memcpy(src_lo0[p] + (size_t)k*32u + lane*4u, bl +  0, 4);
                memcpy(src_lo1[p] + (size_t)k*32u + lane*4u, bl +  4, 4);
                memcpy(src_hi0[p] + (size_t)k*32u + lane*4u, bl +  8, 4);
                memcpy(src_hi1[p] + (size_t)k*32u + lane*4u, bl + 12, 4);
            }
        }
        free(polys[p]);
    }

    /* Stage 2B: Evaluate 4 cosets in Uniform GF(2^32) + Hash 768 B leaves into Merkle tree */
    uint8_t (*tree)[32] = (uint8_t (*)[32])malloc((size_t)(2u * n_leaves) * 32u);
    for (uint32_t cid = 0; cid < 4u; cid++) {
        uint32_t x_coset = cid << T->log_k;
        for (int p = 0; p < 3; p++) {
            memcpy(ws_lo0[p], src_lo0[p], (size_t)n_k * 32u);
            memcpy(ws_lo1[p], src_lo1[p], (size_t)n_k * 32u);
            memcpy(ws_hi0[p], src_hi0[p], (size_t)n_k * 32u);
            memcpy(ws_hi1[p], src_hi1[p], (size_t)n_k * 32u);
            for (int i = (int)T->log_k - 1; i >= 0; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < n_k; blk += stride) {
                    uint32_t tw = T->tw_b32[i][(x_coset | blk) >> (i + 1)];
                    for (uint32_t j = 0; j < half; j++) {
                        uint32_t i0 = blk + j, i1 = blk + j + half;
                        for (uint32_t b = 0; b < 32u; b++) {
                            uint32_t u = (uint32_t)ws_lo0[p][(size_t)i0*32u+b]
                                       | ((uint32_t)ws_lo1[p][(size_t)i0*32u+b] << 8)
                                       | ((uint32_t)ws_hi0[p][(size_t)i0*32u+b] << 16)
                                       | ((uint32_t)ws_hi1[p][(size_t)i0*32u+b] << 24);
                            uint32_t v = (uint32_t)ws_lo0[p][(size_t)i1*32u+b]
                                       | ((uint32_t)ws_lo1[p][(size_t)i1*32u+b] << 8)
                                       | ((uint32_t)ws_hi0[p][(size_t)i1*32u+b] << 16)
                                       | ((uint32_t)ws_hi1[p][(size_t)i1*32u+b] << 24);
                            bf32_bfly(&u, &v, tw, T->mu16);
                            ws_lo0[p][(size_t)i0*32u+b] = (uint8_t)u;        ws_lo1[p][(size_t)i0*32u+b] = (uint8_t)(u >> 8);
                            ws_hi0[p][(size_t)i0*32u+b] = (uint8_t)(u >> 16); ws_hi1[p][(size_t)i0*32u+b] = (uint8_t)(u >> 24);
                            ws_lo0[p][(size_t)i1*32u+b] = (uint8_t)v;        ws_lo1[p][(size_t)i1*32u+b] = (uint8_t)(v >> 8);
                            ws_hi0[p][(size_t)i1*32u+b] = (uint8_t)(v >> 16); ws_hi1[p][(size_t)i1*32u+b] = (uint8_t)(v >> 24);
                        }
                    }
                }
            }
        }
        uint32_t leaf_base = x_coset >> 1;
        for (uint32_t loc = 0; loc < (n_k >> 1); loc++) {
            uint8_t leaf[768]; uint8_t *dst = leaf;
            for (int p = 0; p < 3; p++) {
                for (int s = 0; s < 2; s++) {
                    uint32_t pt = 2u * loc + (uint32_t)s;
                    memcpy(dst +  0, ws_lo0[p] + (size_t)pt*32u, 32);
                    memcpy(dst + 32, ws_lo1[p] + (size_t)pt*32u, 32);
                    memcpy(dst + 64, ws_hi0[p] + (size_t)pt*32u, 32);
                    memcpy(dst + 96, ws_hi1[p] + (size_t)pt*32u, 32);
                    dst += 128;
                }
            }
            mithril_b3_hash_768(leaf, tree[n_leaves + leaf_base + loc]);
        }
    }
    for (uint32_t i = n_leaves - 1u; i >= 1u; i--)
        mithril_b3_hash_parent(tree[2u * i], tree[2u * i + 1u], tree[i]);
    memcpy(out_root, tree[1], 32);

    free(tree);
    for (int p = 0; p < 3; p++) {
        free(src_lo0[p]); free(src_lo1[p]); free(src_hi0[p]); free(src_hi1[p]);
        free(ws_lo0[p]);  free(ws_lo1[p]);  free(ws_hi0[p]);  free(ws_hi1[p]);
    }
}

#endif /* MITHRIL_RS32_COMMIT_CUH */
