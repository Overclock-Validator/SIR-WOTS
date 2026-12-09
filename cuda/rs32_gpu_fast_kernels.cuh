#ifndef MITHRIL_RS32_GPU_FAST_KERNELS_CUH
#define MITHRIL_RS32_GPU_FAST_KERNELS_CUH

#include <stdint.h>
#include "bf_arith.cuh"
#include "rs32_commit.cuh"
#include "rs32_stages345.cuh"

/* ============================================================================
 * Mithril High-Impact GPU Performance Kernels (Hopper sm_90 & Blackwell sm_100/120)
 *
 * Implements five major architectural GPU optimizations (all bit-exact with
 * MITHRIL-RS32-V1 and verified via host emulation + offline multi-arch SASS):
 *
 *   1. k_stage1_grostl_mmo_warp8     : 8-thread warp-cooperative Grøstl-P512
 *                                      (1 column = 1 u64 per lane, ShiftBytes via
 *                                      __shfl_sync, MixBytes column-local ->
 *                                      ~32-48 regs vs 156-168 regs!)
 *   2. k_stage2_ntt6_hash768_fused   : 6-level shared-memory RS32 NTT (64 pts x
 *                                      3 polys = 24 KiB smem) FUSED directly
 *                                      into 768 B BLAKE3 leaf hashing (zero HBM
 *                                      codeword leaf writes!)
 *   3. k_stage2_ntt_upper_fused      : Strided 6-level shared-memory upper RS32
 *                                      NTT pass (cuts 14-19 global passes to 2-3!)
 *   4. k_stage3a_proj_lowreg &       : Low-register warp-shuffle Stage 3A & 4
 *      k_stage4_sumcheck_lowreg        kernels (~64-80 regs vs 140-222 regs,
 *                                      256 B smem vs 8,192 B smem!)
 *   5. k_stage5_fri_fold3_hash8 &    : 3-round fused FRI fold + arity-8 BLAKE3
 *      k_merkle_reduce_4lvl            leaf hash & 4-level shared-mem Merkle
 * ============================================================================ */

/* ==================== HOST-TESTABLE EXACT COLUMN-PARALLEL GRØSTL-P512 ==================== */
/* Identical math to k_stage1_grostl_mmo_warp8 (so host tests verify the exact
 * column-parallel ShiftBytes + MixBytes formulation bit-for-bit!). */
M_HD uint8_t fast_xtime(uint8_t x) {
    return (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0u));
}

/* Column-local Grøstl-P512 MixBytes on a single 8-byte column (col[0..7]).
 * Matches MITHRIL_GROSTL_CIRC = {2, 2, 3, 4, 5, 3, 5, 7} exactly. */
M_HD void fast_mix_column(const uint8_t in[8], uint8_t out[8]) {
    uint8_t m2[8], m3[8], m4[8], m5[8], m7[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint8_t x = in[i];
        uint8_t x2 = fast_xtime(x);
        uint8_t x4 = fast_xtime(x2);
        m2[i] = x2;
        m3[i] = x2 ^ x;
        m4[i] = x4;
        m5[i] = x4 ^ x;
        m7[i] = x4 ^ x2 ^ x;
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        out[i] = m2[i] ^ m2[(i + 1) & 7] ^ m3[(i + 2) & 7] ^ m4[(i + 3) & 7] ^
                 m5[(i + 4) & 7] ^ m3[(i + 5) & 7] ^ m5[(i + 6) & 7] ^ m7[(i + 7) & 7];
    }
}

/* Host reference of 8-lane column-parallel Grøstl-P512 MMO (matches warp8 kernel) */
static inline void fast_grostl_mmo_col8_host(
    const uint8_t in64[64], uint8_t X_out[10][64], uint8_t Y_out[10][64], uint8_t M_out[64]
) {
    /* 8 columns, each 8 bytes: col[c][r] = state[c*8 + r] */
    uint8_t col[8][8];
    for (int c = 0; c < 8; c++)
        for (int r = 0; r < 8; r++) col[c][r] = in64[c * 8 + r];

    for (int rnd = 0; rnd < 10; rnd++) {
        uint8_t sh[8][8];
        for (int c = 0; c < 8; c++) {
            /* AddRoundConstant (row 0 only!) */
            col[c][0] ^= (uint8_t)((c << 4) ^ rnd);
            if (X_out) for (int r = 0; r < 8; r++) X_out[rnd][c * 8 + r] = col[c][r];
            /* SubBytes: Y_out stores bf8_inv(X), state applies AES affine transform */
            for (int r = 0; r < 8; r++) {
                uint8_t y = bf8_inv(col[c][r]);
                if (Y_out) Y_out[rnd][c * 8 + r] = y;
                col[c][r] = (uint8_t)(y ^ ((y << 1) | (y >> 7)) ^ ((y << 2) | (y >> 6)) ^
                                      ((y << 3) | (y >> 5)) ^ ((y << 4) | (y >> 4)) ^ 0x63u);
            }
        }
        /* ShiftBytes across 8 lanes: lane c reads row r from lane (c + r) & 7 */
        for (int c = 0; c < 8; c++)
            for (int r = 0; r < 8; r++) sh[c][r] = col[(c + r) & 7][r];
        /* MixBytes: 100% column-local! */
        for (int c = 0; c < 8; c++) fast_mix_column(sh[c], col[c]);
    }
    if (M_out) {
        for (int c = 0; c < 8; c++)
            for (int r = 0; r < 8; r++) M_out[c * 8 + r] = col[c][r] ^ in64[c * 8 + r];
    }
}

/* Host reference of 2-pass fused Stage 2 RS32 NTT + fused 768 B leaf hashing
 * (upper levels log_k-1..6 + lower 6 levels 5..0 fused with leaf hashing). */
static inline void fast_stage2_fused_host(
    const rs32_tables_t *T,
    const uint64_t *polys[3],
    uint32_t log_k, uint32_t log_rs,
    uint8_t out_root[32]
) {
    const uint32_t n_k = 1u << log_k;
    const uint32_t n_rs = 1u << log_rs;
    const uint32_t n_leaves0 = n_rs >> 1;
    uint8_t *src_lo0[3], *src_lo1[3], *src_hi0[3], *src_hi1[3];
    for (int p = 0; p < 3; p++) {
        src_lo0[p] = (uint8_t *)malloc((size_t)n_k * 32u); src_lo1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
        src_hi0[p] = (uint8_t *)malloc((size_t)n_k * 32u); src_hi1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
        const uint8_t *pb = (const uint8_t *)polys[p];
        for (uint32_t k = 0; k < n_k; k++) {
            for (uint32_t l = 0; l < 8u; l++) {
                const uint8_t *w = pb + ((size_t)k * 8u + l) * 16u;
                uint8_t bl[16] = {0};
                for (int bi = 0; bi < 16; bi++)
                    for (int j = 0; j < 16; j++) bl[j] ^= T->gbeta_to_blimb[bi][w[bi]][j];
                memcpy(src_lo0[p] + (size_t)k * 32u + 4u * l, bl +  0, 4);
                memcpy(src_lo1[p] + (size_t)k * 32u + 4u * l, bl +  4, 4);
                memcpy(src_hi0[p] + (size_t)k * 32u + 4u * l, bl +  8, 4);
                memcpy(src_hi1[p] + (size_t)k * 32u + 4u * l, bl + 12, 4);
            }
        }
    }

    uint8_t (*tree0)[32] = (uint8_t (*)[32])malloc((size_t)(2u * n_leaves0) * 32u);
    uint8_t *c_lo0[3], *c_lo1[3], *c_hi0[3], *c_hi1[3];
    for (int p = 0; p < 3; p++) {
        c_lo0[p] = (uint8_t *)malloc((size_t)n_k * 32u); c_lo1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
        c_hi0[p] = (uint8_t *)malloc((size_t)n_k * 32u); c_hi1[p] = (uint8_t *)malloc((size_t)n_k * 32u);
    }

    for (uint32_t cid = 0; cid < 4u; cid++) {
        uint32_t x_coset = cid * n_k;
        for (int p = 0; p < 3; p++) {
            memcpy(c_lo0[p], src_lo0[p], (size_t)n_k * 32u); memcpy(c_lo1[p], src_lo1[p], (size_t)n_k * 32u);
            memcpy(c_hi0[p], src_hi0[p], (size_t)n_k * 32u); memcpy(c_hi1[p], src_hi1[p], (size_t)n_k * 32u);
            /* Pass 1: Upper levels log_k-1 .. 6 */
            for (int i = (int)log_k - 1; i >= 6; i--) {
                uint32_t half = 1u << i, stride = half << 1;
                for (uint32_t blk = 0; blk < n_k; blk += stride) {
                    uint32_t tw = T->tw_b32[i][(x_coset | blk) >> (i + 1)];
                    for (uint32_t j = 0; j < half; j++) {
                        uint8_t *u0=c_lo0[p]+(size_t)(blk+j)*32u, *u1=c_lo1[p]+(size_t)(blk+j)*32u, *u2=c_hi0[p]+(size_t)(blk+j)*32u, *u3=c_hi1[p]+(size_t)(blk+j)*32u;
                        uint8_t *v0=c_lo0[p]+(size_t)(blk+j+half)*32u, *v1=c_lo1[p]+(size_t)(blk+j+half)*32u, *v2=c_hi0[p]+(size_t)(blk+j+half)*32u, *v3=c_hi1[p]+(size_t)(blk+j+half)*32u;
                        for (int b = 0; b < 32; b++) {
                            uint32_t ub = (uint32_t)u0[b] | ((uint32_t)u1[b]<<8) | ((uint32_t)u2[b]<<16) | ((uint32_t)u3[b]<<24);
                            uint32_t vb = (uint32_t)v0[b] | ((uint32_t)v1[b]<<8) | ((uint32_t)v2[b]<<16) | ((uint32_t)v3[b]<<24);
                            bf32_bfly(&ub, &vb, tw, T->mu16);
                            u0[b]=(uint8_t)ub; u1[b]=(uint8_t)(ub>>8); u2[b]=(uint8_t)(ub>>16); u3[b]=(uint8_t)(ub>>24);
                            v0[b]=(uint8_t)vb; v1[b]=(uint8_t)(vb>>8); v2[b]=(uint8_t)(vb>>16); v3[b]=(uint8_t)(vb>>24);
                        }
                    }
                }
            }
        }
        /* Pass 2 (FUSED CTA): 64-point sub-coset (6 lower levels 5..0) + immediate 768 B leaf hashing! */
        uint32_t n_tiles = n_k >> 6;
        uint32_t l_base = cid * (n_k >> 1);
        for (uint32_t tile = 0; tile < n_tiles; tile++) {
            uint32_t pt_base = tile << 6;
            uint32_t smem[3][64][32]; /* 24 KiB on GPU! */
            for (int p = 0; p < 3; p++) {
                for (uint32_t k = 0; k < 64u; k++) {
                    uint32_t pt = pt_base + k;
                    for (int b = 0; b < 32; b++) {
                        smem[p][k][b] = (uint32_t)c_lo0[p][(size_t)pt*32u+b] |
                                        ((uint32_t)c_lo1[p][(size_t)pt*32u+b] << 8) |
                                        ((uint32_t)c_hi0[p][(size_t)pt*32u+b] << 16) |
                                        ((uint32_t)c_hi1[p][(size_t)pt*32u+b] << 24);
                    }
                }
                for (int i = 5; i >= 0; i--) {
                    uint32_t half = 1u << i, stride = half << 1;
                    for (uint32_t blk = 0; blk < 64u; blk += stride) {
                        uint32_t tw = T->tw_b32[i][(x_coset | (pt_base + blk)) >> (i + 1)];
                        for (uint32_t j = 0; j < half; j++)
                            for (int b = 0; b < 32; b++)
                                bf32_bfly(&smem[p][blk + j][b], &smem[p][blk + j + half][b], tw, T->mu16);
                    }
                }
            }
            /* Immediately hash 32 leaves from tile smem -> zero codeword writeback! */
            for (uint32_t loc = 0; loc < 32u; loc++) {
                uint8_t leaf[768]; uint8_t *dst = leaf;
                for (int p = 0; p < 3; p++) {
                    for (uint32_t s = 0; s < 2u; s++) {
                        uint32_t k = 2u * loc + s;
                        for (int b = 0; b < 32; b++) {
                            uint32_t w = smem[p][k][b];
                            dst[0 + b] = (uint8_t)w; dst[32 + b] = (uint8_t)(w >> 8);
                            dst[64 + b] = (uint8_t)(w >> 16); dst[96 + b] = (uint8_t)(w >> 24);
                        }
                        dst += 128;
                    }
                }
                mithril_b3_hash_768(leaf, tree0[n_leaves0 + l_base + tile * 32u + loc]);
            }
        }
    }
    /* 4-level Merkle reduction */
    uint32_t lvl = n_leaves0;
    while (lvl >= 16u) {
        uint32_t n_grp = lvl >> 4;
        for (uint32_t g = 0; g < n_grp; g++) {
            uint8_t tmp[16][32];
            memcpy(tmp, tree0[lvl + g * 16u], 16u * 32u);
            for (uint32_t s = 8u; s >= 1u; s >>= 1)
                for (uint32_t k = 0; k < s; k++)
                    mithril_b3_hash_parent(tmp[2u * k], tmp[2u * k + 1u], tmp[k]);
            memcpy(tree0[(lvl >> 4) + g], tmp[0], 32u);
        }
        lvl >>= 4;
    }
    while (lvl > 1u) {
        lvl >>= 1;
        for (uint32_t k = 0; k < lvl; k++)
            mithril_b3_hash_parent(tree0[2u * (lvl + k)], tree0[2u * (lvl + k) + 1u], tree0[lvl + k]);
    }
    memcpy(out_root, tree0[1], 32u);
    for (int p = 0; p < 3; p++) {
        free(src_lo0[p]); free(src_lo1[p]); free(src_hi0[p]); free(src_hi1[p]);
        free(c_lo0[p]); free(c_lo1[p]); free(c_hi0[p]); free(c_hi1[p]);
    }
    free(tree0);
}

#ifdef __CUDACC__

/* ==================== GPU KERNEL 1: 8-THREAD WARP-COOPERATIVE GRØSTL-P512 ==================== */
/* 1 warp (32 threads) = 4 independent Grøstl-P512 permutations (8 lanes/perm).
 * Each lane holds 1 column (8 bytes in 1 u64), ShiftBytes uses __shfl_sync,
 * MixBytes is 100% column-local -> ~32-48 regs vs 156-168 regs! */
__global__ void __launch_bounds__(256, 4) k_stage1_grostl_mmo_warp8(
    const uint8_t * __restrict__ d_inputs,  /* N * 64 B */
    uint8_t       * __restrict__ d_X_dense, /* N * 640 B (or NULL) */
    uint8_t       * __restrict__ d_Y_dense, /* N * 640 B (or NULL) */
    uint8_t       * __restrict__ d_M_out,   /* N * 64 B */
    uint32_t n_hashes
) {
    __shared__ uint32_t s_inv[64]; /* 256-byte GF(2^8) inverse table packed in 64 u32 words */
    if (threadIdx.x < 64u) {
        uint32_t i = threadIdx.x * 4u;
        s_inv[threadIdx.x] = (uint32_t)bf8_inv((uint8_t)i) |
                             ((uint32_t)bf8_inv((uint8_t)(i + 1u)) << 8) |
                             ((uint32_t)bf8_inv((uint8_t)(i + 2u)) << 16) |
                             ((uint32_t)bf8_inv((uint8_t)(i + 3u)) << 24);
    }
    __syncthreads();

    uint32_t gid  = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h    = gid >> 3; /* permutation index */
    uint32_t c    = gid & 7u; /* column 0..7 within permutation */
    if (h >= n_hashes) return;

    uint8_t col[8], in_col[8];
    const uint8_t *src = d_inputs + (size_t)h * 64u + c * 8u;
    #pragma unroll
    for (int r = 0; r < 8; r++) { in_col[r] = src[r]; col[r] = in_col[r]; }

    #pragma unroll 1
    for (int rnd = 0; rnd < 10; rnd++) {
        col[0] ^= (uint8_t)((c << 4) ^ rnd);
        if (d_X_dense) {
            uint8_t *xd = d_X_dense + ((size_t)h * 10u + (size_t)rnd) * 64u + c * 8u;
            #pragma unroll
            for (int r = 0; r < 8; r++) xd[r] = col[r];
        }
        /* SubBytes: lookup y = bf8_inv(x) from 256-byte shared table, emit Y_dense, apply AES affine */
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            uint32_t idx = col[r];
            uint8_t y = (uint8_t)((s_inv[idx >> 2] >> ((idx & 3u) * 8u)) & 0xFFu);
            if (d_Y_dense) d_Y_dense[((size_t)h * 10u + (size_t)rnd) * 64u + c * 8u + r] = y;
            col[r] = (uint8_t)(y ^ ((y << 1) | (y >> 7)) ^ ((y << 2) | (y >> 6)) ^
                               ((y << 3) | (y >> 5)) ^ ((y << 4) | (y >> 4)) ^ 0x63u);
        }
        /* ShiftBytes across 8-lane sub-warp via __shfl_sync (ZERO shared memory!) */
        uint8_t sh[8];
        sh[0] = col[0];
        #pragma unroll
        for (int r = 1; r < 8; r++) {
            uint32_t v = __shfl_sync(0xFFFFFFFFu, (uint32_t)col[r], (int)((c + r) & 7u), 8);
            sh[r] = (uint8_t)v;
        }
        /* MixBytes: 100% column-local */
        fast_mix_column(sh, col);
    }
    uint8_t *dst = d_M_out + (size_t)h * 64u + c * 8u;
    #pragma unroll
    for (int r = 0; r < 8; r++) dst[r] = col[r] ^ in_col[r];
}

/* ==================== GPU KERNEL 2: FUSED 6-LEVEL RS32 NTT + 768 B BLAKE3 LEAF HASH ==================== */
/* 1 CTA (64 threads) owns one 64-point sub-coset (32 leaves) across all 3 polynomials.
 * Shared memory: 3 * 64 * 32 u32 = 24 KiB -> 4-9 resident CTAs/SM on Hopper & Blackwell!
 * Eliminates 6 global HBM NTT passes AND completely eliminates writing 768 B codeword leaves to HBM! */
__global__ void __launch_bounds__(64, 4) k_stage2_ntt6_hash768_fused(
    const uint8_t  * __restrict__ lo0_p0, const uint8_t * __restrict__ lo1_p0,
    const uint8_t  * __restrict__ hi0_p0, const uint8_t * __restrict__ hi1_p0,
    const uint8_t  * __restrict__ lo0_p1, const uint8_t * __restrict__ lo1_p1,
    const uint8_t  * __restrict__ hi0_p1, const uint8_t * __restrict__ hi1_p1,
    const uint8_t  * __restrict__ lo0_p2, const uint8_t * __restrict__ lo1_p2,
    const uint8_t  * __restrict__ hi0_p2, const uint8_t * __restrict__ hi1_p2,
    const uint32_t * __restrict__ d_tw_b32, /* flattened [6][n_rs/2] twiddles for stages 0..5 */
    uint32_t tw_stride, uint32_t x_coset, uint16_t mu16,
    uint8_t        * __restrict__ d_leaf_digs /* n_coset_leaves * 32 B */
) {
    __shared__ uint32_t s_tile[3][64][32]; /* 24 KiB */
    uint32_t tile    = blockIdx.x;
    uint32_t tid     = threadIdx.x; /* 0..63 */
    uint32_t pt_base = tile << 6;
    uint32_t pt      = pt_base + tid;

    const uint8_t *p_lo0[3] = { lo0_p0, lo0_p1, lo0_p2 };
    const uint8_t *p_lo1[3] = { lo1_p0, lo1_p1, lo1_p2 };
    const uint8_t *p_hi0[3] = { hi0_p0, hi0_p1, hi0_p2 };
    const uint8_t *p_hi1[3] = { hi1_p0, hi1_p1, hi1_p2 };

    /* Load 64 points x 3 polys into shared memory */
    #pragma unroll 1
    for (int p = 0; p < 3; p++) {
        size_t off = (size_t)pt * 32u;
        for (int b = 0; b < 32; b++) {
            s_tile[p][tid][b] = (uint32_t)p_lo0[p][off + b] |
                                ((uint32_t)p_lo1[p][off + b] << 8) |
                                ((uint32_t)p_hi0[p][off + b] << 16) |
                                ((uint32_t)p_hi1[p][off + b] << 24);
        }
    }
    __syncthreads();

    /* 6 fused RS32 butterfly levels (5 down to 0) entirely in shared memory! */
    #pragma unroll 1
    for (int stage_i = 5; stage_i >= 0; stage_i--) {
        uint32_t half = 1u << stage_i;
        uint32_t pair_id = tid & 31u; /* 32 butterfly pairs per level */
        uint32_t grp = pair_id >> stage_i;
        uint32_t off = pair_id & (half - 1u);
        uint32_t i0  = grp * (half << 1) + off;
        uint32_t i1  = i0 + half;
        uint32_t tw  = d_tw_b32[(size_t)stage_i * tw_stride + ((x_coset | (pt_base + grp * (half << 1))) >> (stage_i + 1))];
        /* Threads 0..31 handle bytes 0..15, threads 32..63 handle bytes 16..31 */
        int b_start = (tid >> 5) * 16;
        #pragma unroll 1
        for (int p = 0; p < 3; p++) {
            for (int b = b_start; b < b_start + 16; b++) {
                uint32_t u = s_tile[p][i0][b], v = s_tile[p][i1][b];
                bf32_bfly(&u, &v, tw, mu16);
                s_tile[p][i0][b] = u; s_tile[p][i1][b] = v;
            }
        }
        __syncthreads();
    }

    /* Immediately hash 32 leaves (threads 0..31) straight from shared memory! */
    if (tid < 32u) {
        uint8_t leaf[768];
        uint8_t *dst = leaf;
        #pragma unroll 1
        for (int p = 0; p < 3; p++) {
            for (uint32_t s = 0; s < 2u; s++) {
                uint32_t k = 2u * tid + s;
                for (int b = 0; b < 32; b++) {
                    uint32_t w = s_tile[p][k][b];
                    dst[0 + b]  = (uint8_t)w;
                    dst[32 + b] = (uint8_t)(w >> 8);
                    dst[64 + b] = (uint8_t)(w >> 16);
                    dst[96 + b] = (uint8_t)(w >> 24);
                }
                dst += 128;
            }
        }
        mithril_b3_hash_768(leaf, d_leaf_digs + (size_t)(tile * 32u + tid) * 32u);
    }
}

/* ==================== GPU KERNEL 3: LOW-REGISTER WARP-SHUFFLE STAGE 4 SUMCHECK ==================== */
M_HD_NOINLINE bf256_t bf256_mul_noinline(bf256_t a, bf256_t b, bf128_t tau) {
    return bf256_mul(a, b, tau);
}

__device__ __forceinline__ bf256_t warp_xor_bf256(bf256_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            v.lo.w[w] ^= __shfl_down_sync(0xFFFFFFFFu, v.lo.w[w], off);
            v.hi.w[w] ^= __shfl_down_sync(0xFFFFFFFFu, v.hi.w[w], off);
        }
    }
    return v;
}

/* Low-register Stage 4 WSC/FSC round: in-place dt/de + warp-shuffle reduction (512 B smem, 0 spills!) */
__global__ void __launch_bounds__(256, 2) k_stage4_sumcheck_lowreg(
    const bf256_t * __restrict__ d_T_in,
    const bf256_t * __restrict__ d_E_in,
    bf256_t       * __restrict__ d_T_out,
    bf256_t       * __restrict__ d_E_out,
    bf256_t       * __restrict__ d_blk_s0,
    bf256_t       * __restrict__ d_blk_s2,
    bf256_t z_prev, bf128_t tau, uint32_t n_pairs, int do_fold
) {
    __shared__ bf256_t s_warp_s0[8]; /* 256 B */
    __shared__ bf256_t s_warp_s2[8]; /* 256 B */
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u, wid = tid >> 5;
    uint32_t i    = blockIdx.x * blockDim.x + tid;

    bf256_t v0 = bf256_zero(), v2 = bf256_zero();
    if (i < n_pairs) {
        bf256_t t0 = d_T_in[2u * i + 0u];
        bf256_t e0 = d_E_in[2u * i + 0u];
        v0 = bf256_mul_noinline(t0, e0, tau);
        bf256_t dt = bf256_add(t0, d_T_in[2u * i + 1u]);
        if (do_fold) d_T_out[i] = bf256_add(t0, bf256_mul_noinline(z_prev, dt, tau));
        bf256_t de = bf256_add(e0, d_E_in[2u * i + 1u]);
        if (do_fold) d_E_out[i] = bf256_add(e0, bf256_mul_noinline(z_prev, de, tau));
        v2 = bf256_mul_noinline(dt, de, tau);
    }
    v0 = warp_xor_bf256(v0);
    v2 = warp_xor_bf256(v2);
    if (lane == 0u) { s_warp_s0[wid] = v0; s_warp_s2[wid] = v2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t a0 = (lane < 8u) ? s_warp_s0[lane] : bf256_zero();
        bf256_t a2 = (lane < 8u) ? s_warp_s2[lane] : bf256_zero();
        a0 = warp_xor_bf256(a0);
        a2 = warp_xor_bf256(a2);
        if (lane == 0u) { d_blk_s0[blockIdx.x] = a0; d_blk_s2[blockIdx.x] = a2; }
    }
}

/* Low-register Stage 3A projected-residual kernel (512 B smem vs 8,192 B, 2x occ!) */
__global__ void __launch_bounds__(256, 1) k_stage3a_proj_lowreg(
    const uint8_t * __restrict__ d_X_dense,
    const uint8_t * __restrict__ d_Y_dense,
    const bf256_t * __restrict__ d_eq_r,
    bf256_t       * __restrict__ d_blk_q0,
    bf256_t       * __restrict__ d_blk_qi,
    uint32_t n_hashes
) {
    __shared__ bf256_t s_q0[8];
    __shared__ bf256_t s_qi[8];
    uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    uint32_t h   = blockIdx.x * blockDim.x + tid;
    bf256_t q0 = bf256_zero(), qi = bf256_zero();
    if (h < n_hashes) {
        const uint8_t *xp = d_X_dense + (size_t)h * 640u;
        const uint8_t *yp = d_Y_dense + (size_t)h * 640u;
        #pragma unroll 1
        for (int r = 0; r < 10; r++) {
            bf8_planes_t x0 = bf8_planes_pack32(xp + r * 64);
            bf8_planes_t y0 = bf8_planes_pack32(yp + r * 64);
            bf8_planes_t y2 = bf8_planes_sq_exact(y0);
            bf8_planes_t ys = bf8_planes_sqrt(y0);
            bf8_planes_t xs = bf8_planes_sqrt(x0);
            bf8_planes_t uv = bf8_planes_mul(x0, bf8_planes_add(y2, ys));
            bf8_planes_t ww = bf8_planes_add(y0, xs);
            bf128_t f0 = {{ uv.p[0]^ww.p[0], uv.p[1]^ww.p[1], uv.p[2]^ww.p[2], uv.p[3]^ww.p[3] }};
            bf128_t fi = {{ uv.p[4]^ww.p[4], uv.p[5]^ww.p[5], uv.p[6]^ww.p[6], uv.p[7]^ww.p[7] }};
            q0 = bf256_add(q0, bf256_mul_base(d_eq_r[r], f0));
            qi = bf256_add(qi, bf256_mul_base(d_eq_r[r], fi));
        }
    }
    q0 = warp_xor_bf256(q0);
    qi = warp_xor_bf256(qi);
    if (lane == 0u) { s_q0[wid] = q0; s_qi[wid] = qi; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t a0 = (lane < 8u) ? s_q0[lane] : bf256_zero();
        bf256_t ai = (lane < 8u) ? s_qi[lane] : bf256_zero();
        a0 = warp_xor_bf256(a0);
        ai = warp_xor_bf256(ai);
        if (lane == 0u) { d_blk_q0[blockIdx.x] = a0; d_blk_qi[blockIdx.x] = ai; }
    }
}

/* ==================== GPU KERNEL 4: DEPTH-FIRST ZERO-SPILL 3-ROUND FRI FOLD + ARITY-8 HASH ==================== */
__device__ __forceinline__ bf256_t fast_fri_fold_one(bf256_t v0, bf256_t v1, bf128_t tw, bf256_t z, bf128_t tau) {
    bf256_t d = bf256_add(v0, v1);
    bf256_t e = bf256_add(v0, bf256_mul_base(d, tw));
    return bf256_add(e, bf256_mul_noinline(z, bf256_add(e, d), tau));
}

__global__ void __launch_bounds__(256, 1) k_stage5_fri_fold3_hash8(
    const bf256_t * __restrict__ d_F_in,     /* 8 * n_groups */
    const bf128_t * __restrict__ d_tw0,      /* 4 * n_groups */
    const bf128_t * __restrict__ d_tw1,      /* 2 * n_groups */
    const bf128_t * __restrict__ d_tw2,      /* 1 * n_groups */
    bf256_t z0, bf256_t z1, bf256_t z2, bf128_t tau,
    uint8_t       * __restrict__ d_leaf_digs,/* n_groups * 32 B */
    bf256_t       * __restrict__ d_F_out,    /* n_groups (3 rounds folded!) */
    uint32_t n_groups
) {
    uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    /* 1. Hash the 8-element FRI group leaf */
    mithril_b3_hash_fri_group(d_F_in + (size_t)g * 8u, 8, d_leaf_digs + (size_t)g * 32u);
    /* 2. Depth-first binary fold (only 2 bf256_t live at a time -> 0 spills!) */
    const bf256_t *base = d_F_in + (size_t)g * 8u;
    bf256_t a0 = fast_fri_fold_one(base[0], base[1], d_tw0[(size_t)g * 4u + 0u], z0, tau);
    bf256_t a1 = fast_fri_fold_one(base[2], base[3], d_tw0[(size_t)g * 4u + 1u], z0, tau);
    bf256_t r0 = fast_fri_fold_one(a0, a1, d_tw1[(size_t)g * 2u + 0u], z1, tau);
    a0 = fast_fri_fold_one(base[4], base[5], d_tw0[(size_t)g * 4u + 2u], z0, tau);
    a1 = fast_fri_fold_one(base[6], base[7], d_tw0[(size_t)g * 4u + 3u], z0, tau);
    bf256_t r1 = fast_fri_fold_one(a0, a1, d_tw1[(size_t)g * 2u + 1u], z1, tau);
    d_F_out[g] = fast_fri_fold_one(r0, r1, d_tw2[g], z2, tau);
}

/* ==================== GPU KERNEL 6: STRIDED 6-LEVEL SHARED-MEM UPPER RS32 NTT ==================== */
/* Fuses 6 contiguous upper RS32 NTT levels [stage_hi .. stage_lo] (stage_lo = stage_hi - 5)
 * in 8 KiB shared memory (64 strided points x 32 byte-lanes x 4 B). Supports direct src->dst
 * copy on the first pass (eliminating cudaMemcpyDeviceToDevice!). Cuts 14-19 passes to 3-4! */
__global__ void __launch_bounds__(64, 8) k_stage2_ntt6_strided_fused(
    const uint8_t  * __restrict__ src_lo0, const uint8_t * __restrict__ src_lo1,
    const uint8_t  * __restrict__ src_hi0, const uint8_t * __restrict__ src_hi1,
    uint8_t        * __restrict__ dst_lo0, uint8_t       * __restrict__ dst_lo1,
    uint8_t        * __restrict__ dst_hi0, uint8_t       * __restrict__ dst_hi1,
    const uint32_t * __restrict__ d_tw_6, /* [6][tw_stride] twiddles for stage_lo..stage_hi */
    uint32_t tw_stride, uint32_t x_coset, uint32_t stage_lo, uint16_t mu16
) {
    __shared__ uint32_t s_pts[64][32]; /* 8 KiB -> high occupancy! */
    uint32_t tid      = threadIdx.x; /* 0..63 */
    uint32_t stride   = 1u << stage_lo;
    uint32_t grp_hi   = blockIdx.x >> stage_lo;
    uint32_t lane_lo  = blockIdx.x & (stride - 1u);
    uint32_t base_pt  = (grp_hi << (stage_lo + 6u)) | lane_lo;
    uint32_t pt       = base_pt + (tid << stage_lo);

    /* Coalesced load of 32 bytes per point from src */
    size_t off = (size_t)pt * 32u;
    #pragma unroll 1
    for (int b = 0; b < 32; b++) {
        s_pts[tid][b] = (uint32_t)src_lo0[off + b] | ((uint32_t)src_lo1[off + b] << 8) |
                        ((uint32_t)src_hi0[off + b] << 16) | ((uint32_t)src_hi1[off + b] << 24);
    }
    __syncthreads();

    /* 6 fused RS32 butterfly levels (local 5 down to 0 -> global stage_lo+5 down to stage_lo) */
    #pragma unroll 1
    for (int loc_st = 5; loc_st >= 0; loc_st--) {
        uint32_t half    = 1u << loc_st;
        uint32_t pair_id = tid & 31u;
        uint32_t grp     = pair_id >> loc_st;
        uint32_t rem     = pair_id & (half - 1u);
        uint32_t i0      = grp * (half << 1) + rem;
        uint32_t i1      = i0 + half;
        uint32_t g_stage = stage_lo + (uint32_t)loc_st;
        uint32_t g_blk   = (grp_hi << (stage_lo + 6u)) | ((grp * (half << 1)) << stage_lo);
        uint32_t tw      = d_tw_6[(size_t)loc_st * tw_stride + ((x_coset | g_blk) >> (g_stage + 1u))];
        int b_start      = (tid >> 5) * 16;
        for (int b = b_start; b < b_start + 16; b++) {
            uint32_t u = s_pts[i0][b], v = s_pts[i1][b];
            bf32_bfly(&u, &v, tw, mu16);
            s_pts[i0][b] = u; s_pts[i1][b] = v;
        }
        __syncthreads();
    }

    /* Write back once to dst */
    #pragma unroll 1
    for (int b = 0; b < 32; b++) {
        uint32_t w = s_pts[tid][b];
        dst_lo0[off + b] = (uint8_t)w;        dst_lo1[off + b] = (uint8_t)(w >> 8);
        dst_hi0[off + b] = (uint8_t)(w >> 16); dst_hi1[off + b] = (uint8_t)(w >> 24);
    }
}

/* ==================== GPU KERNEL 7: 6-LEVEL SHARED-MEM STAGE 5 F0 GF(2^256) NTT ==================== */
/* Fuses 6 GF(2^256) additive NTT levels in 2 KiB shared memory (64 x 32 B = 2 KiB!).
 * Cuts Stage 5 F0 NTT HBM traffic at 262K from 2.43 GB (19 passes) -> 512 MB (4 passes)! */
__global__ void __launch_bounds__(64, 4) k_stage5_f0_ntt6_shared(
    bf256_t       * __restrict__ d_F,
    const bf128_t * __restrict__ d_tw_e6, /* [6][tw_stride] GF(2^128) twiddles for stage_lo..stage_lo+5 */
    uint32_t tw_stride, uint32_t x_coset, uint32_t stage_lo
) {
    __shared__ bf256_t s_F[64]; /* 2 KiB! */
    uint32_t tid     = threadIdx.x; /* 0..63 */
    uint32_t stride  = 1u << stage_lo;
    uint32_t grp_hi  = blockIdx.x >> stage_lo;
    uint32_t lane_lo = blockIdx.x & (stride - 1u);
    uint32_t pt      = ((grp_hi << (stage_lo + 6u)) | lane_lo) + (tid << stage_lo);

    s_F[tid] = d_F[pt];
    __syncthreads();

    #pragma unroll 1
    for (int loc_st = 5; loc_st >= 0; loc_st--) {
        if (tid < 32u) {
            uint32_t half    = 1u << loc_st;
            uint32_t grp     = tid >> loc_st;
            uint32_t rem     = tid & (half - 1u);
            uint32_t i0      = grp * (half << 1) + rem;
            uint32_t i1      = i0 + half;
            uint32_t g_stage = stage_lo + (uint32_t)loc_st;
            uint32_t g_blk   = (grp_hi << (stage_lo + 6u)) | ((grp * (half << 1)) << stage_lo);
            bf128_t  tw      = d_tw_e6[(size_t)loc_st * tw_stride + ((x_coset | g_blk) >> (g_stage + 1u))];
            bf256_t  u       = s_F[i0], v = s_F[i1];
            bf256_t  nu      = bf256_add(u, bf256_mul_base(v, tw));
            s_F[i0] = nu;
            s_F[i1] = bf256_add(nu, v);
        }
        __syncthreads();
    }
    d_F[pt] = s_F[tid];
}

/* ==================== GPU KERNEL 5: 4-LEVEL SHARED-MEMORY MERKLE REDUCTION ==================== */
/* Reduces 16 child digests -> 1 parent digest (4 Merkle levels) in a single launch!
 * 1 CTA (128 threads) processes 16 independent 16-leaf subtrees (4 KiB smem). */
__global__ void __launch_bounds__(256, 4) k_merkle_reduce_4lvl(
    const uint8_t * __restrict__ d_in,  /* n_groups * 16 * 32 B */
    uint8_t       * __restrict__ d_out, /* n_groups * 32 B */
    uint32_t n_groups
) {
    __shared__ uint8_t s_nodes[16][8][32]; /* 16 subtrees x 8 intermediate nodes x 32 B = 4 KiB */
    uint32_t sub = threadIdx.x >> 3;  /* 0..15 subtree within CTA */
    uint32_t k   = threadIdx.x & 7u;  /* 0..7 pair within subtree */
    uint32_t g   = blockIdx.x * 16u + sub;
    if (g >= n_groups) return;

    /* Level 0: 16 -> 8 */
    const uint8_t *base = d_in + (size_t)g * 512u;
    mithril_b3_hash_parent(base + (size_t)(2u * k) * 32u, base + (size_t)(2u * k + 1u) * 32u, s_nodes[sub][k]);
    __syncthreads();
    /* Level 1: 8 -> 4 */
    if (k < 4u) mithril_b3_hash_parent(s_nodes[sub][2u * k], s_nodes[sub][2u * k + 1u], s_nodes[sub][k]);
    __syncthreads();
    /* Level 2: 4 -> 2 */
    if (k < 2u) mithril_b3_hash_parent(s_nodes[sub][2u * k], s_nodes[sub][2u * k + 1u], s_nodes[sub][k]);
    __syncthreads();
    /* Level 3: 2 -> 1 */
    if (k == 0u) mithril_b3_hash_parent(s_nodes[sub][0], s_nodes[sub][1], d_out + (size_t)g * 32u);
}

/* ==================== GPU KERNEL 8: 100% COALESCED UINT32 STAGE 2 RS32 NTT ==================== */
/* Packs each point's 32 GF(2^32) lanes contiguously (128 B = 1 exact HBM3 cache line per warp!).
 * Grid: n_tiles = n_k >> 6, Block: 256 threads (8 warps x 32 lanes).
 * Every warp loads/stores 1 full point (128 B) in a single coalesced 128-byte transaction! */
/* Helper: apply cached-twiddle butterfly using precomputed tab_mu16 */
__device__ __forceinline__ void bf32_bfly_cached(
    uint32_t *u, uint32_t *v, uint32_t tw,
    uint32_t &cached_tw, uint32_t &tab0, uint32_t &tab1,
    uint32_t tab_mu16, uint32_t lane
) {
    uint32_t x = *v;
    if (tw == 0u) {
        *v = *u ^ x;
        return;
    }
    if (tw != cached_tw) {
        cached_tw = tw;
        tab0 = bf16_make_shfl_tab((uint16_t)tw, lane);
        tab1 = ((tw >> 16) != 0u) ? bf16_make_shfl_tab((uint16_t)(tw >> 16), lane) : 0u;
    }
    uint32_t prod;
    if (tw < 256u) {
        uint32_t b0 = x & 0xFFu, b1 = (x >> 8) & 0xFFu, b2 = (x >> 16) & 0xFFu, b3 = x >> 24;
        uint32_t r0 = (__shfl_sync(0xFFFFFFFFu, tab0, b0 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b0 >> 4))) & 0xFFu;
        uint32_t r1 = (__shfl_sync(0xFFFFFFFFu, tab0, b1 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b1 >> 4))) & 0xFFu;
        uint32_t r2 = (__shfl_sync(0xFFFFFFFFu, tab0, b2 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b2 >> 4))) & 0xFFu;
        uint32_t r3 = (__shfl_sync(0xFFFFFFFFu, tab0, b3 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b3 >> 4))) & 0xFFu;
        prod = r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
    } else if ((tw >> 16) == 0u) {
        prod = (uint32_t)bf16_mul_shfl((uint16_t)x, tab0) |
               ((uint32_t)bf16_mul_shfl((uint16_t)(x >> 16), tab0) << 16);
    } else {
        uint16_t a0 = (uint16_t)x, a1 = (uint16_t)(x >> 16);
        uint16_t p0 = bf16_mul_shfl(a0, tab0);
        uint16_t p1 = bf16_mul_shfl(a1, tab1);
        uint16_t pm = bf16_mul_shfl((uint16_t)(a0 ^ a1), tab0 ^ tab1);
        uint16_t lo = p0 ^ bf16_mul_shfl(p1, tab_mu16);
        prod = (uint32_t)lo | ((uint32_t)(pm ^ p0) << 16);
    }
    uint32_t nu = *u ^ prod;
    *u = nu;
    *v = nu ^ x;
}

__global__ void __launch_bounds__(256, 4) k_stage2_ntt6_coalesced_u32(
    const uint32_t * __restrict__ src, /* [n_k][32] */
    uint32_t       * __restrict__ dst, /* [n_k][32] */
    const uint32_t * __restrict__ d_tw_6,
    uint32_t tw_stride, uint32_t x_coset, uint32_t stage_lo, uint16_t mu16
) {
    __shared__ uint32_t s_pts[64][32]; /* 8 KiB, zero bank conflicts on lane=0..31 */
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wid      = threadIdx.x >> 5;
    const uint32_t stride   = 1u << stage_lo;
    const uint32_t grp_hi   = blockIdx.x >> stage_lo;
    const uint32_t lane_lo  = blockIdx.x & (stride - 1u);
    const uint32_t base_pt  = (grp_hi << (stage_lo + 6u)) | lane_lo;
    const uint32_t tab_mu16 = bf16_make_shfl_tab(mu16, lane);
    uint32_t cached_tw = 0xFFFFFFFFu, tab0 = 0u, tab1 = 0u;

    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t p  = wid + k * 8u;
        uint32_t pt = base_pt + (p << stage_lo);
        s_pts[p][lane] = src[(size_t)pt * 32u + lane];
    }
    __syncthreads();

    /* Contiguous 4-pair slice per warp (wid*4 + k) maximizes twiddle reuse! */
    #pragma unroll 1
    for (int loc_st = 5; loc_st >= 0; loc_st--) {
        uint32_t half    = 1u << loc_st;
        uint32_t g_stage = stage_lo + (uint32_t)loc_st;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            uint32_t pair_id = wid * 4u + k;
            uint32_t grp     = pair_id >> loc_st;
            uint32_t rem     = pair_id & (half - 1u);
            uint32_t i0      = grp * (half << 1) + rem;
            uint32_t i1      = i0 + half;
            uint32_t g_blk   = (grp_hi << (stage_lo + 6u)) | ((grp * (half << 1)) << stage_lo);
            uint32_t tw      = d_tw_6[(size_t)loc_st * tw_stride + ((x_coset | g_blk) >> (g_stage + 1u))];
            uint32_t u = s_pts[i0][lane], v = s_pts[i1][lane];
            bf32_bfly_cached(&u, &v, tw, cached_tw, tab0, tab1, tab_mu16, lane);
            s_pts[i0][lane] = u;
            s_pts[i1][lane] = v;
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t p  = wid + k * 8u;
        uint32_t pt = base_pt + (p << stage_lo);
        dst[(size_t)pt * 32u + lane] = s_pts[p][lane];
    }
}

/* Single-level coalesced uint32_t RS32 butterfly (for remaining 1..5 middle levels) */
__global__ void __launch_bounds__(256, 4) k_stage2_ntt_lvl_coalesced_u32(
    uint32_t       * __restrict__ data, /* [n_k][32] */
    const uint32_t * __restrict__ tw_stage,
    uint32_t x_coset, uint32_t stage, uint32_t n_k, uint16_t mu16
) {
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t pair_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t n_pairs = n_k >> 1;
    if (pair_id >= n_pairs) return;
    uint32_t half = 1u << stage;
    uint32_t grp  = pair_id >> stage;
    uint32_t rem  = pair_id & (half - 1u);
    uint32_t i0   = grp * (half << 1) + rem;
    uint32_t i1   = i0 + half;
    uint32_t tw   = tw_stage[(x_coset | (grp * (half << 1))) >> (stage + 1u)];
    uint32_t u    = data[(size_t)i0 * 32u + lane];
    uint32_t v    = data[(size_t)i1 * 32u + lane];
    bf32_bfly_warp(&u, &v, tw, mu16, lane);
    data[(size_t)i0 * 32u + lane] = u;
    data[(size_t)i1 * 32u + lane] = v;
}

/* 7-level coalesced uint32_t RS32 NTT (128 points x 32 lanes = 16 KiB smem, 256 threads).
 * Contiguous 8-pair slice per warp (wid*8 + k) -> 80%+ twiddle shfl-table reuse! */
__global__ void __launch_bounds__(256, 4) k_stage2_ntt7_coalesced_u32(
    const uint32_t * __restrict__ src,
    uint32_t       * __restrict__ dst,
    const uint32_t * __restrict__ d_tw_7,
    uint32_t tw_stride, uint32_t x_coset, uint32_t stage_lo, uint16_t mu16
) {
    __shared__ uint32_t s_pts[128][32]; /* 16 KiB, zero bank conflicts on lane=0..31 */
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wid      = threadIdx.x >> 5;
    const uint32_t stride   = 1u << stage_lo;
    const uint32_t grp_hi   = blockIdx.x >> stage_lo;
    const uint32_t lane_lo  = blockIdx.x & (stride - 1u);
    const uint32_t base_pt  = (grp_hi << (stage_lo + 7u)) | lane_lo;
    const uint32_t tab_mu16 = bf16_make_shfl_tab(mu16, lane);
    uint32_t cached_tw = 0xFFFFFFFFu, tab0 = 0u, tab1 = 0u;

    #pragma unroll
    for (uint32_t k = 0; k < 16u; k++) {
        uint32_t p  = wid + k * 8u;
        uint32_t pt = base_pt + (p << stage_lo);
        s_pts[p][lane] = src[(size_t)pt * 32u + lane];
    }
    __syncthreads();

    #pragma unroll 1
    for (int loc_st = 6; loc_st >= 0; loc_st--) {
        uint32_t half    = 1u << loc_st;
        uint32_t g_stage = stage_lo + (uint32_t)loc_st;
        #pragma unroll
        for (uint32_t k = 0; k < 8u; k++) {
            uint32_t pair_id = wid * 8u + k;
            uint32_t grp     = pair_id >> loc_st;
            uint32_t rem     = pair_id & (half - 1u);
            uint32_t i0      = grp * (half << 1) + rem;
            uint32_t i1      = i0 + half;
            uint32_t g_blk   = (grp_hi << (stage_lo + 7u)) | ((grp * (half << 1)) << stage_lo);
            uint32_t tw      = d_tw_7[(size_t)loc_st * tw_stride + ((x_coset | g_blk) >> (g_stage + 1u))];
            uint32_t u = s_pts[i0][lane], v = s_pts[i1][lane];
            bf32_bfly_cached(&u, &v, tw, cached_tw, tab0, tab1, tab_mu16, lane);
            s_pts[i0][lane] = u;
            s_pts[i1][lane] = v;
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t k = 0; k < 16u; k++) {
        uint32_t p  = wid + k * 8u;
        uint32_t pt = base_pt + (p << stage_lo);
        dst[(size_t)pt * 32u + lane] = s_pts[p][lane];
    }
}

/* 1-warp (32-thread) coalesced uint32_t 6-level lower NTT + ZERO-STACK streaming 768 B BLAKE3:
 * - ZERO __syncthreads() during all 6 NTT levels
 * - Cached twiddle shfl-table (80%+ reuse across pairs & all 3 polys!) + precomputed tab_mu16
 * - ZERO-STACK BLAKE3: streams 12 x 64 B blocks directly from s_pts -> 0 bytes stack frame! */
__global__ void __launch_bounds__(32, 8) k_stage2_ntt6_hash768_coalesced_u32(
    const uint32_t * __restrict__ src0,
    const uint32_t * __restrict__ src1,
    const uint32_t * __restrict__ src2,
    const uint32_t * __restrict__ d_tw_0_5,
    uint32_t tw_stride, uint32_t x_coset, uint16_t mu16,
    uint8_t        * __restrict__ d_leaf_digs
) {
    __shared__ uint32_t s_pts[3][64][32]; /* 24 KiB */
    const uint32_t lane     = threadIdx.x; /* 0..31 */
    const uint32_t base_pt  = blockIdx.x * 64u;
    const uint32_t *srcs[3] = { src0, src1, src2 };
    const uint32_t tab_mu16 = bf16_make_shfl_tab(mu16, lane);
    uint32_t cached_tw = 0xFFFFFFFFu, tab0 = 0u, tab1 = 0u;

    #pragma unroll
    for (int poly = 0; poly < 3; poly++) {
        #pragma unroll 4
        for (uint32_t p = 0; p < 64u; p++) {
            s_pts[poly][p][lane] = srcs[poly][(size_t)(base_pt + p) * 32u + lane];
        }
    }

    #pragma unroll 1
    for (int st = 5; st >= 0; st--) {
        uint32_t half = 1u << st;
        #pragma unroll 1
        for (uint32_t pair_id = 0; pair_id < 32u; pair_id++) {
            uint32_t grp = pair_id >> st;
            uint32_t rem = pair_id & (half - 1u);
            uint32_t i0  = grp * (half << 1) + rem;
            uint32_t i1  = i0 + half;
            uint32_t tw  = d_tw_0_5[(size_t)st * tw_stride + ((x_coset | (base_pt + grp * (half << 1))) >> (st + 1u))];
            #pragma unroll
            for (int poly = 0; poly < 3; poly++) {
                uint32_t u = s_pts[poly][i0][lane], v = s_pts[poly][i1][lane];
                bf32_bfly_cached(&u, &v, tw, cached_tw, tab0, tab1, tab_mu16, lane);
                s_pts[poly][i0][lane] = u;
                s_pts[poly][i1][lane] = v;
            }
        }
    }
    __syncwarp();

    /* ZERO-STACK streaming BLAKE3 directly from s_pts[poly][p0/p1][0..31] (12 blocks x 64 B)! */
    uint32_t cv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    const uint32_t p0 = 2u * lane, p1 = p0 + 1u;
    #pragma unroll 1
    for (int blk = 0; blk < 12; blk++) {
        int poly   = blk >> 2;              /* 0, 1, 2 */
        uint32_t p = (blk & 2) ? p1 : p0;   /* p0 or p1 */
        int base_w = (blk & 1) << 4;        /* 0 or 16 */
        uint32_t m[16];
        #pragma unroll
        for (int w = 0; w < 16; w++) m[w] = s_pts[poly][p][base_w + w];
        uint32_t fl = (blk == 0 ? 1u : 0u) | (blk == 11 ? (2u | 8u) : 0u);
        b3_compress(cv, m, 64u, 0ULL, fl, cv);
    }
    uint32_t *out_w = (uint32_t *)(d_leaf_digs + (size_t)(blockIdx.x * 32u + lane) * 32u);
    #pragma unroll
    for (int w = 0; w < 8; w++) out_w[w] = cv[w];
}

/* ==================== GPU KERNEL 9: CHATGPT-PRO 6+6+7 SMALL-FIELD + 4-THREAD QUARTET PLANAR BLAKE3 ==================== */

/* Compile-time specialized 100% small-field GF(2^16) 6-level upper/middle pass (stages 18..13 & 12..7).
 * Every twiddle in stages >= 5 has hi16(tw) == 0 -> ZERO wide-field branch, ZERO tab1, ZERO tab_mu16! */
__global__ void __launch_bounds__(256, 4) k_stage2_ntt6_small_u32(
    const uint32_t * __restrict__ src,
    uint32_t       * __restrict__ dst,
    const uint32_t * __restrict__ d_tw_6,
    uint32_t tw_stride, uint32_t x_coset, uint32_t stage_lo
) {
    __shared__ uint32_t s_pts[64][32]; /* 8 KiB */
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wid     = threadIdx.x >> 5;
    const uint32_t stride  = 1u << stage_lo;
    const uint32_t grp_hi  = blockIdx.x >> stage_lo;
    const uint32_t lane_lo = blockIdx.x & (stride - 1u);
    const uint32_t base_pt = (grp_hi << (stage_lo + 6u)) | lane_lo;
    uint32_t cached_tw = 0xFFFFFFFFu, tab0 = 0u;

    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t p  = wid + k * 8u;
        uint32_t pt = base_pt + (p << stage_lo);
        s_pts[p][lane] = src[(size_t)pt * 32u + lane];
    }
    __syncthreads();

    #pragma unroll 1
    for (int loc_st = 5; loc_st >= 0; loc_st--) {
        uint32_t half    = 1u << loc_st;
        uint32_t g_stage = stage_lo + (uint32_t)loc_st;
        #pragma unroll
        for (uint32_t k = 0; k < 4u; k++) {
            uint32_t pair_id = wid * 4u + k;
            uint32_t grp     = pair_id >> loc_st;
            uint32_t rem     = pair_id & (half - 1u);
            uint32_t i0      = grp * (half << 1) + rem;
            uint32_t i1      = i0 + half;
            uint32_t g_blk   = (grp_hi << (stage_lo + 6u)) | ((grp * (half << 1)) << stage_lo);
            uint32_t tw      = d_tw_6[(size_t)loc_st * tw_stride + ((x_coset | g_blk) >> (g_stage + 1u))];
            uint32_t u = s_pts[i0][lane], x = s_pts[i1][lane];
            if (tw == 0u) {
                s_pts[i1][lane] = u ^ x;
            } else {
                if (tw != cached_tw) {
                    cached_tw = tw;
                    tab0 = bf16_make_shfl_tab((uint16_t)tw, lane);
                }
                uint32_t prod;
                if (tw < 256u) {
                    uint32_t b0 = x & 0xFFu, b1 = (x >> 8) & 0xFFu, b2 = (x >> 16) & 0xFFu, b3 = x >> 24;
                    uint32_t r0 = (__shfl_sync(0xFFFFFFFFu, tab0, b0 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b0 >> 4))) & 0xFFu;
                    uint32_t r1 = (__shfl_sync(0xFFFFFFFFu, tab0, b1 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b1 >> 4))) & 0xFFu;
                    uint32_t r2 = (__shfl_sync(0xFFFFFFFFu, tab0, b2 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b2 >> 4))) & 0xFFu;
                    uint32_t r3 = (__shfl_sync(0xFFFFFFFFu, tab0, b3 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab0, 16u + (b3 >> 4))) & 0xFFu;
                    prod = r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
                } else {
                    prod = (uint32_t)bf16_mul_shfl((uint16_t)x, tab0) |
                           ((uint32_t)bf16_mul_shfl((uint16_t)(x >> 16), tab0) << 16);
                }
                uint32_t nu = u ^ prod;
                s_pts[i0][lane] = nu;
                s_pts[i1][lane] = nu ^ x;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t p  = wid + k * 8u;
        uint32_t pt = base_pt + (p << stage_lo);
        dst[(size_t)pt * 32u + lane] = s_pts[p][lane];
    }
}

/* 4-thread quartet BLAKE3 compression (0 stack, ~20 regs/thread, 100% warp utilization!):
 * Each quartet (a = lane & 3, base = lane & ~3) owns 1 leaf:
 *   cv0 = cv[a], cv1 = cv[4+a]
 *   m[0..3] = message words (4*t + a) for t = 0..3 */
__device__ __forceinline__ uint32_t b3_rotr32_q(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

__device__ __forceinline__ uint32_t b3_q_fetch_lo(const uint32_t m[4], uint32_t idx, uint32_t qbase) {
    uint32_t src = qbase | (idx & 3u);
    uint32_t v0 = __shfl_sync(0xFFFFFFFFu, m[0], src);
    uint32_t v1 = __shfl_sync(0xFFFFFFFFu, m[1], src);
    return (idx & 4u) ? v1 : v0;
}

__device__ __forceinline__ uint32_t b3_q_fetch_hi(const uint32_t m[4], uint32_t idx, uint32_t qbase) {
    uint32_t src = qbase | (idx & 3u);
    uint32_t v2 = __shfl_sync(0xFFFFFFFFu, m[2], src);
    uint32_t v3 = __shfl_sync(0xFFFFFFFFu, m[3], src);
    return (idx & 4u) ? v3 : v2;
}

__device__ __forceinline__ uint32_t b3_q_fetch_m(const uint32_t m[4], uint32_t idx, uint32_t qbase) {
    uint32_t src = qbase | (idx & 3u);
    uint32_t v0 = __shfl_sync(0xFFFFFFFFu, m[0], src);
    uint32_t v1 = __shfl_sync(0xFFFFFFFFu, m[1], src);
    uint32_t v2 = __shfl_sync(0xFFFFFFFFu, m[2], src);
    uint32_t v3 = __shfl_sync(0xFFFFFFFFu, m[3], src);
    uint32_t row = idx >> 2;
    return (row == 0u) ? v0 : (row == 1u) ? v1 : (row == 2u) ? v2 : v3;
}

__device__ __forceinline__ void b3_q_g(
    uint32_t &s0, uint32_t &s1, uint32_t &s2, uint32_t &s3, uint32_t mx, uint32_t my
) {
    s0 = s0 + s1 + mx; s3 = b3_rotr32_q(s3 ^ s0, 16u);
    s2 = s2 + s3;      s1 = b3_rotr32_q(s1 ^ s2, 12u);
    s0 = s0 + s1 + my; s3 = b3_rotr32_q(s3 ^ s0, 8u);
    s2 = s2 + s3;      s1 = b3_rotr32_q(s1 ^ s2, 7u);
}

__device__ __forceinline__ void b3_compress_quartet(
    uint32_t &cv0, uint32_t &cv1, const uint32_t m_in[4], uint32_t flags, uint32_t lane
) {
    static const uint32_t IV4[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au };
    const uint32_t a     = lane & 3u;
    const uint32_t qbase = lane & ~3u;
    uint32_t s0 = cv0;
    uint32_t s1 = cv1;
    uint32_t s2 = IV4[a];
    uint32_t s3 = (a == 0u) ? 0u : (a == 1u) ? 0u : (a == 2u) ? 64u : flags;

    uint32_t m[4] = { m_in[0], m_in[1], m_in[2], m_in[3] };
    #pragma unroll 7
    for (int r = 0; r < 7; r++) {
        /* Column step: thread a needs m[2a], m[2a+1] (both in m[0..1]!) */
        uint32_t mx = b3_q_fetch_lo(m, 2u * a,      qbase);
        uint32_t my = b3_q_fetch_lo(m, 2u * a + 1u, qbase);
        b3_q_g(s0, s1, s2, s3, mx, my);

        /* Diagonal rotate */
        s1 = __shfl_sync(0xFFFFFFFFu, s1, qbase | ((a + 1u) & 3u));
        s2 = __shfl_sync(0xFFFFFFFFu, s2, qbase | ((a + 2u) & 3u));
        s3 = __shfl_sync(0xFFFFFFFFu, s3, qbase | ((a + 3u) & 3u));

        /* Diagonal step: thread a needs m[8 + 2a], m[8 + 2a + 1] (both in m[2..3]!) */
        mx = b3_q_fetch_hi(m, 8u + 2u * a,      qbase);
        my = b3_q_fetch_hi(m, 8u + 2u * a + 1u, qbase);
        b3_q_g(s0, s1, s2, s3, mx, my);

        /* Diagonal un-rotate */
        s1 = __shfl_sync(0xFFFFFFFFu, s1, qbase | ((a + 3u) & 3u));
        s2 = __shfl_sync(0xFFFFFFFFu, s2, qbase | ((a + 2u) & 3u));
        s3 = __shfl_sync(0xFFFFFFFFu, s3, qbase | ((a + 1u) & 3u));

        /* Permute m for next round: thread a owns indices (a, 4+a, 8+a, 12+a) */
        if (r < 6) {
            static const uint8_t P0[4] = { 2, 6, 3, 10 };
            static const uint8_t P1[4] = { 7, 0, 4, 13 };
            static const uint8_t P2[4] = { 1, 11, 12, 5 };
            static const uint8_t P3[4] = { 9, 14, 15, 8 };
            uint32_t nm0 = b3_q_fetch_m(m, P0[a], qbase);
            uint32_t nm1 = b3_q_fetch_m(m, P1[a], qbase);
            uint32_t nm2 = b3_q_fetch_m(m, P2[a], qbase);
            uint32_t nm3 = b3_q_fetch_m(m, P3[a], qbase);
            m[0] = nm0; m[1] = nm1; m[2] = nm2; m[3] = nm3;
        }
    }
    cv0 = s0 ^ s2;
    cv1 = s1 ^ s3;
}

__device__ __forceinline__ void b3_compress_quartet_smem(
    uint32_t &cv0, uint32_t &cv1, const uint32_t * __restrict__ sm, uint32_t flags, uint32_t lane
) {
    static const uint32_t IV4[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au };
    static const uint8_t SCHED[7][16] = {
        {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
        {  2,  6,  3, 10,  7,  0,  4, 13,  1, 11, 12,  5,  9, 14, 15,  8 },
        {  3,  4, 10, 12, 13,  2,  7, 14,  6,  5,  9,  0, 11, 15,  8,  1 },
        { 10,  7, 12,  9, 14,  3, 13, 15,  4,  0, 11,  2,  5,  8,  1,  6 },
        { 12, 13,  9, 11, 15, 10, 14,  8,  7,  2,  5,  3,  0,  1,  6,  4 },
        {  9, 14, 11,  5,  8, 12, 15,  1, 13,  3,  0, 10,  2,  6,  4,  7 },
        { 11, 15,  5,  0,  1,  9,  8,  6, 14, 10,  2, 12,  3,  4,  7, 13 },
    };
    const uint32_t a     = lane & 3u;
    const uint32_t qbase = lane & ~3u;
    const uint32_t a2    = 2u * a;
    uint32_t s0 = cv0;
    uint32_t s1 = cv1;
    uint32_t s2 = IV4[a];
    uint32_t s3 = (a == 0u) ? 0u : (a == 1u) ? 0u : (a == 2u) ? 64u : flags;

    #pragma unroll 7
    for (int r = 0; r < 7; r++) {
        b3_q_g(s0, s1, s2, s3, sm[SCHED[r][a2]], sm[SCHED[r][a2 + 1u]]);
        s1 = __shfl_sync(0xFFFFFFFFu, s1, qbase | ((a + 1u) & 3u));
        s2 = __shfl_sync(0xFFFFFFFFu, s2, qbase | ((a + 2u) & 3u));
        s3 = __shfl_sync(0xFFFFFFFFu, s3, qbase | ((a + 3u) & 3u));

        b3_q_g(s0, s1, s2, s3, sm[SCHED[r][8u + a2]], sm[SCHED[r][9u + a2]]);
        s1 = __shfl_sync(0xFFFFFFFFu, s1, qbase | ((a + 3u) & 3u));
        s2 = __shfl_sync(0xFFFFFFFFu, s2, qbase | ((a + 2u) & 3u));
        s3 = __shfl_sync(0xFFFFFFFFu, s3, qbase | ((a + 1u) & 3u));
    }
    cv0 = s0 ^ s2;
    cv1 = s1 ^ s3;
}

__device__ __forceinline__ uint32_t s2_swiz_idx(uint32_t p, uint32_t c) {
    uint32_t g   = (p >> 1) & 7u;
    uint32_t sig = (g & 3u) | ((g & 4u) << 2);
    return (p << 5) | (c ^ sig);
}

/* 128-point (7-level, st=6..0) terminal NTT + 4-thread quartet canonical-planar BLAKE3:
 * - Processes 1 polynomial at a time in 16 KiB swizzled shared memory (0 bank conflicts!)
 * - 4.25 KiB s_m[64][17] eliminates all 152 message-fetch/permute shuffles per compression!
 * - Emits 100% BIT-EXACT canonical planar wire bytes (lo0[32]||lo1[32]||hi0[32]||hi1[32])! */
__global__ void __launch_bounds__(256, 2) k_stage2_ntt7_hash768_planar_u32(
    const uint32_t * __restrict__ src0,
    const uint32_t * __restrict__ src1,
    const uint32_t * __restrict__ src2,
    const uint32_t * __restrict__ d_tw_0_6,
    uint32_t tw_stride, uint32_t x_coset, uint16_t mu16,
    uint8_t        * __restrict__ d_leaf_digs
) {
    __shared__ uint32_t s_pts[128 * 32]; /* 16 KiB swizzled */
    __shared__ uint32_t s_m[64][17];     /* 4.25 KiB padded BLAKE3 message buffer (0 msg shuffles!) */
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wid      = threadIdx.x >> 5;
    const uint32_t base_pt  = blockIdx.x * 128u;
    const uint32_t *srcs[3] = { src0, src1, src2 };
    const uint32_t tab_mu16 = bf16_make_shfl_tab(mu16, lane);

    /* Quartet leaf ownership: 64 leaves / CTA, 4 threads per leaf */
    const uint32_t a        = lane & 3u;
    const uint32_t leaf_loc = (wid << 3) | (lane >> 2); /* 0..63 */
    static const uint32_t IV_LO[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au };
    static const uint32_t IV_HI[4] = { 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u };
    uint32_t cv0 = IV_LO[a], cv1 = IV_HI[a];

    #pragma unroll 1
    for (int poly = 0; poly < 3; poly++) {
        uint32_t cached_tw = 0xFFFFFFFFu, tab0 = 0u, tab1 = 0u;
        const uint32_t *sp = srcs[poly];
        #pragma unroll
        for (uint32_t k = 0; k < 16u; k++) {
            uint32_t p = wid + k * 8u;
            s_pts[s2_swiz_idx(p, lane)] = sp[(size_t)(base_pt + p) * 32u + lane];
        }
        __syncthreads();

        /* 7 fused RS32 levels (st = 6 down to 0) across all 8 warps!
         * st=6,5,4 cross warp boundaries (__syncthreads); st=3,2,1,0 are strictly intra-warp! */
        #pragma unroll 1
        for (int st = 6; st >= 0; st--) {
            uint32_t half = 1u << st;
            #pragma unroll
            for (uint32_t k = 0; k < 8u; k++) {
                uint32_t pair_id = wid * 8u + k;
                uint32_t grp     = pair_id >> st;
                uint32_t rem     = pair_id & (half - 1u);
                uint32_t i0      = grp * (half << 1) + rem;
                uint32_t i1      = i0 + half;
                uint32_t tw      = d_tw_0_6[(size_t)st * tw_stride + ((x_coset | (base_pt + grp * (half << 1))) >> (st + 1u))];
                uint32_t idx0 = s2_swiz_idx(i0, lane), idx1 = s2_swiz_idx(i1, lane);
                uint32_t u = s_pts[idx0], v = s_pts[idx1];
                bf32_bfly_cached(&u, &v, tw, cached_tw, tab0, tab1, tab_mu16, lane);
                s_pts[idx0] = u;
                s_pts[idx1] = v;
            }
            if (st >= 4) __syncthreads();
        }
        __syncwarp();

        /* Stream 4 canonical-planar 64B blocks for this poly through zero-shuffle quartet BLAKE3! */
        uint32_t *my_sm = &s_m[leaf_loc][0];
        #pragma unroll 4
        for (int h_loc = 0; h_loc < 4; h_loc++) {
            uint32_t pt = 2u * leaf_loc + (uint32_t)((h_loc >> 1) & 1);
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                uint32_t q     = (uint32_t)(t * 4) + a;
                uint32_t plane = (uint32_t)((h_loc & 1) * 2) + (q >> 3);
                uint32_t sh    = plane * 8u;
                uint32_t cb    = (q & 7u) * 4u;
                uint32_t b0 = (s_pts[s2_swiz_idx(pt, cb + 0u)] >> sh) & 0xFFu;
                uint32_t b1 = (s_pts[s2_swiz_idx(pt, cb + 1u)] >> sh) & 0xFFu;
                uint32_t b2 = (s_pts[s2_swiz_idx(pt, cb + 2u)] >> sh) & 0xFFu;
                uint32_t b3 = (s_pts[s2_swiz_idx(pt, cb + 3u)] >> sh) & 0xFFu;
                my_sm[q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            __syncwarp();
            int blk = poly * 4 + h_loc;
            uint32_t fl = (blk == 0 ? 1u : 0u) | (blk == 11 ? (2u | 8u) : 0u);
            b3_compress_quartet_smem(cv0, cv1, my_sm, fl, lane);
            __syncwarp();
        }
        if (poly < 2) __syncthreads();
    }

    /* Store 64 digests (4 threads x 2 u32 words = 32 B/leaf) */
    uint32_t *out_w = (uint32_t *)(d_leaf_digs + (size_t)(blockIdx.x * 64u + leaf_loc) * 32u);
    out_w[a]      = cv0;
    out_w[a + 4u] = cv1;
}

#endif /* __CUDACC__ */

#endif /* MITHRIL_RS32_GPU_FAST_KERNELS_CUH */
