/*
 * mithril_gpu_prover.cu — Mithril CUDA Milestone 1 Interoperable GPU Prover
 *
 * Implements GPU Stage 1 (Grøstl-P512 MMO witness + bit-transpose) and
 * GPU Stage 2 (RS32 narrow-768B B-limb packing + Uniform GF(2^32) additive
 * novel-basis NTT + standard single-chunk 768 B BLAKE3 Merkle tree) matching
 * poh-wots-pq/experiments/mithril_rs32.c bit-for-bit, plus full H2D/D2H +
 * stage timing and differential verification against experiments/proofs/mithril_rs16_8k_diff.bin.
 *
 * Build (H100 sm_90):
 *   nvcc -O3 -arch=sm_90 -lineinfo -std=c++17 mithril_gpu_prover.cu -o mithril_gpu_prover
 * Run differential 8K check:
 *   ./mithril_gpu_prover --diff=../experiments/proofs/mithril_rs16_8k_diff.bin --iters=10
 * Scale benchmark (8K/16K/64K/262K/1M):
 *   ./mithril_gpu_prover --log-n=18 --iters=10
 */

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <vector>

#include "mithril_config.h"
#include "bf_arith.cuh"
#include "rs32_commit.cuh"
#include "rs32_stages345.cuh"
#include "rs32_gpu_fast_kernels.cuh"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

/* ==================== STAGE 1 GPU KERNEL: GRØSTL-P512 MMO + BIT-TRANSPOSE ==================== */
/* 1 thread block (128 threads) = 1 block of 128 hashes (`h_hi`), matching p1_stage1_worker!
 * Reuses a single 8 KiB shared-memory slab across the 12 states (well within 48 KiB smem limit!). */
__global__ void k_stage1_grostl_mmo(
    const uint8_t * __restrict__ d_inputs, /* N * 64 B */
    uint64_t      * __restrict__ d_poly0,  /* N * 16 * 16 B = 2 * N * 16 u64 */
    uint64_t      * __restrict__ d_poly1,
    uint64_t      * __restrict__ d_poly2,
    uint8_t       * __restrict__ d_X_dense,/* NULL if REGEN_XY */
    uint8_t       * __restrict__ d_Y_dense,/* NULL if REGEN_XY */
    uint32_t                     n_hh
) {
    uint32_t h_hi = blockIdx.x;
    uint32_t k    = threadIdx.x; /* 0..127 */
    if (h_hi >= n_hh) return;

    __shared__ uint8_t s_one[128][64]; /* 8 KiB total -> high SM occupancy! */
    uint32_t h = (h_hi << 7) | k;
    uint8_t in64[64], X[10][64], Y[10][64], O[64];
    const uint8_t *src = d_inputs + (size_t)h * 64u;
    for (int i = 0; i < 64; i++) in64[i] = src[i];

    mithril_grostl_mmo_witness(in64, d_X_dense ? X : NULL, Y, O);

    if (d_X_dense) {
        for (int r = 0; r < 10; r++) {
            uint8_t *xd = d_X_dense + ((size_t)h * 10u + (size_t)r) * 64u;
            uint8_t *yd = d_Y_dense + ((size_t)h * 10u + (size_t)r) * 64u;
            for (int i = 0; i < 64; i++) { xd[i] = X[r][i]; yd[i] = Y[r][i]; }
        }
    }

    uint64_t *dsts[3] = { d_poly0, d_poly1, d_poly2 };
    for (uint32_t st_idx = 0; st_idx < 12u; st_idx++) {
        const uint8_t *cur = (st_idx == 0u) ? in64 : (st_idx <= 10u) ? Y[st_idx - 1u] : O;
        for (int i = 0; i < 64; i++) s_one[k][i] = cur[i];
        __syncthreads();

        uint32_t m = st_idx >> 2;
        uint32_t s = st_idx & 3u;
        for (uint32_t cb = k; cb < 512u; cb += 128u) {
            uint32_t c = cb >> 3, b = cb & 7u;
            uint64_t mlo = 0, mhi = 0;
            for (uint32_t t = 0; t < 64u; t++) {
                if ((s_one[t][c] >> b) & 1u)      mlo |= 1ULL << t;
                if ((s_one[64 + t][c] >> b) & 1u) mhi |= 1ULL << t;
            }
            uint32_t v = (h_hi << 11) | (s << 9) | cb;
            dsts[m][(size_t)v * 2u + 0u] = mlo;
            dsts[m][(size_t)v * 2u + 1u] = mhi;
        }
        __syncthreads();
    }
}

/* ==================== STAGE 2 GPU KERNELS: B-LIMB PACK + RS32 NTT + 768B BLAKE3 MERKLE ==================== */
__global__ void k_stage2_pack_blimb(
    const uint8_t * __restrict__ poly,       /* n_k * 8 * 16 B */
    const uint8_t * __restrict__ gbeta_lut,  /* [16][256][16] = 64 KiB */
    uint8_t       * __restrict__ lo0,        /* n_k * 32 B */
    uint8_t       * __restrict__ lo1,
    uint8_t       * __restrict__ hi0,
    uint8_t       * __restrict__ hi1,
    uint32_t                     n_k
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; /* 0 .. n_k*8 - 1 */
    if (idx >= n_k * 8u) return;
    uint32_t k = idx >> 3, lane = idx & 7u;
    const uint8_t *w = poly + (size_t)idx * 16u;
    uint32_t bl[4] = {0, 0, 0, 0};
    for (int bi = 0; bi < 16; bi++) {
        const uint32_t *row = (const uint32_t *)(gbeta_lut + ((size_t)bi * 256u + w[bi]) * 16u);
        bl[0] ^= row[0]; bl[1] ^= row[1]; bl[2] ^= row[2]; bl[3] ^= row[3];
    }
    ((uint32_t *)(lo0 + (size_t)k * 32u))[lane] = bl[0];
    ((uint32_t *)(lo1 + (size_t)k * 32u))[lane] = bl[1];
    ((uint32_t *)(hi0 + (size_t)k * 32u))[lane] = bl[2];
    ((uint32_t *)(hi1 + (size_t)k * 32u))[lane] = bl[3];
}

__global__ void k_stage2_pack_u32(
    const uint8_t * __restrict__ poly,       /* n_k * 8 * 16 B */
    const uint8_t * __restrict__ gbeta_lut,  /* [16][256][16] = 64 KiB */
    uint32_t      * __restrict__ dst_u32,    /* [n_k][32] */
    uint32_t                     n_k
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x; /* 0 .. n_k*8 - 1 */
    if (idx >= n_k * 8u) return;
    uint32_t k = idx >> 3, lane = idx & 7u;
    const uint8_t *w = poly + (size_t)idx * 16u;
    uint32_t bl[4] = {0, 0, 0, 0};
    for (int bi = 0; bi < 16; bi++) {
        const uint32_t *row = (const uint32_t *)(gbeta_lut + ((size_t)bi * 256u + w[bi]) * 16u);
        bl[0] ^= row[0]; bl[1] ^= row[1]; bl[2] ^= row[2]; bl[3] ^= row[3];
    }
    uint32_t *out = dst_u32 + (size_t)k * 32u + lane * 4u;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t sh = (uint32_t)j * 8u;
        out[j] = ((bl[0] >> sh) & 0xFFu) |
                 (((bl[1] >> sh) & 0xFFu) << 8) |
                 (((bl[2] >> sh) & 0xFFu) << 16) |
                 (((bl[3] >> sh) & 0xFFu) << 24);
    }
}

__global__ void k_stage2_rs32_ntt_level(
    uint8_t       * __restrict__ lo0,
    uint8_t       * __restrict__ lo1,
    uint8_t       * __restrict__ hi0,
    uint8_t       * __restrict__ hi1,
    const uint32_t * __restrict__ tw_stage,
    uint32_t x_coset, uint32_t stage_i, uint32_t n_k, uint16_t mu16
) {
    /* 1 thread = 1 byte-lane b in 0..31 of 1 butterfly pair (total = (n_k/2) * 32 threads) */
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = (n_k >> 1) * 32u;
    if (tid >= total) return;
    uint32_t pair_id = tid >> 5;
    uint32_t b       = tid & 31u;
    uint32_t half    = 1u << stage_i;
    uint32_t grp     = pair_id / half;
    uint32_t off     = pair_id % half;
    uint32_t i0      = grp * (half << 1) + off;
    uint32_t i1      = i0 + half;
    uint32_t tw      = tw_stage[(x_coset | (grp * (half << 1))) >> (stage_i + 1u)];

    size_t o0 = (size_t)i0 * 32u + b, o1 = (size_t)i1 * 32u + b;
    uint32_t u = (uint32_t)lo0[o0] | ((uint32_t)lo1[o0] << 8) | ((uint32_t)hi0[o0] << 16) | ((uint32_t)hi1[o0] << 24);
    uint32_t v = (uint32_t)lo0[o1] | ((uint32_t)lo1[o1] << 8) | ((uint32_t)hi0[o1] << 16) | ((uint32_t)hi1[o1] << 24);
    bf32_bfly(&u, &v, tw, mu16);
    lo0[o0] = (uint8_t)u; lo1[o0] = (uint8_t)(u >> 8); hi0[o0] = (uint8_t)(u >> 16); hi1[o0] = (uint8_t)(u >> 24);
    lo0[o1] = (uint8_t)v; lo1[o1] = (uint8_t)(v >> 8); hi0[o1] = (uint8_t)(v >> 16); hi1[o1] = (uint8_t)(v >> 24);
}

__global__ void k_stage2_hash_coset_leaves(
    const uint8_t * __restrict__ lo0_0, const uint8_t * __restrict__ lo1_0,
    const uint8_t * __restrict__ hi0_0, const uint8_t * __restrict__ hi1_0,
    const uint8_t * __restrict__ lo0_1, const uint8_t * __restrict__ lo1_1,
    const uint8_t * __restrict__ hi0_1, const uint8_t * __restrict__ hi1_1,
    const uint8_t * __restrict__ lo0_2, const uint8_t * __restrict__ lo1_2,
    const uint8_t * __restrict__ hi0_2, const uint8_t * __restrict__ hi1_2,
    uint8_t       * __restrict__ dst_digs, /* (n_k/2) * 32 B */
    uint32_t                     n_coset_leaves
) {
    uint32_t loc = blockIdx.x * blockDim.x + threadIdx.x;
    if (loc >= n_coset_leaves) return;
    const uint8_t *pl0[3] = { lo0_0, lo0_1, lo0_2 }, *pl1[3] = { lo1_0, lo1_1, lo1_2 };
    const uint8_t *ph0[3] = { hi0_0, hi0_1, hi0_2 }, *ph1[3] = { hi1_0, hi1_1, hi1_2 };
    uint8_t leaf[768];
    uint8_t *dst = leaf;
    for (int p = 0; p < 3; p++) {
        for (uint32_t s = 0; s < 2u; s++) {
            uint32_t pt = 2u * loc + s;
            memcpy(dst +  0, pl0[p] + (size_t)pt * 32u, 32);
            memcpy(dst + 32, pl1[p] + (size_t)pt * 32u, 32);
            memcpy(dst + 64, ph0[p] + (size_t)pt * 32u, 32);
            memcpy(dst + 96, ph1[p] + (size_t)pt * 32u, 32);
            dst += 128;
        }
    }
    mithril_b3_hash_768(leaf, dst_digs + (size_t)loc * 32u);
}

__global__ void k_merkle_reduce_level(
    const uint8_t * __restrict__ children, /* 2 * n_parents * 32 B */
    uint8_t       * __restrict__ parents,  /* n_parents * 32 B */
    uint32_t                     n_parents
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_parents) return;
    mithril_b3_hash_parent(children + (size_t)(2u * i) * 32u,
                           children + (size_t)(2u * i + 1u) * 32u,
                           parents  + (size_t)i * 32u);
}

int main(int argc, char **argv) {
    const char *diff_path = NULL;
    uint32_t log_n = 13u;
    int iters = 10;
    int use_fused_s2 = 1;    /* default: 6-level smem RS32 NTT + fused 768 B leaf hash */
    int use_merkle_4lvl = 1; /* default: 4-level shared-mem Merkle reduction */
    mithril_witness_mode_t wit_mode = MITHRIL_WIT_DENSE_XY;
    for (int i = 1; i < argc; i++) {
        if      (!strncmp(argv[i], "--diff=", 7))  diff_path = argv[i] + 7;
        else if (!strncmp(argv[i], "--log-n=", 8)) log_n = (uint32_t)atoi(argv[i] + 8);
        else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
        else if (!strcmp(argv[i], "--wit=regen"))  wit_mode = MITHRIL_WIT_REGEN_XY;
        else if (!strcmp(argv[i], "--stage2=legacy")) use_fused_s2 = 0;
        else if (!strcmp(argv[i], "--stage2=fused"))  use_fused_s2 = 1;
        else if (!strcmp(argv[i], "--stage2=planar667")) use_fused_s2 = 2;
        else if (!strcmp(argv[i], "--merkle=1lvl"))   use_merkle_4lvl = 0;
        else if (!strcmp(argv[i], "--merkle=4lvl"))   use_merkle_4lvl = 1;
    }

    uint8_t ref_root[32] = {0};
    int has_ref_root = 0;
    uint8_t *h_inputs = NULL;

    if (diff_path) {
        FILE *fp = fopen(diff_path, "rb");
        if (!fp) { fprintf(stderr, "FATAL cannot open %s\n", diff_path); return 1; }
        fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
        uint32_t meta[8], hdr[13];
        if (fread(meta, sizeof(uint32_t), 8, fp) != 8 || meta[0] != 0x4D544431u) { fprintf(stderr, "FATAL diff hdr\n"); return 1; }
        if (fread(hdr, sizeof(uint32_t), 13, fp) != 13) return 1;
        if (fread(ref_root, 1, 32, fp) != 32) return 1;
        has_ref_root = 1;
        log_n = 0; while ((1u << log_n) < meta[1]) log_n++;
        long inp_off = fsz - (long)meta[7] - (long)meta[1] * 64L;
        CUDA_CHECK(cudaMallocHost(&h_inputs, (size_t)meta[1] * 64u));
        fseek(fp, inp_off, SEEK_SET);
        if (fread(h_inputs, 64, meta[1], fp) != meta[1]) return 1;
        fclose(fp);
    }

    mithril_cfg_t cfg;
    if (!mithril_cfg_init(&cfg, log_n, MITHRIL_PROFILE_DIAG_156Q, 0, MITHRIL_RS_RADIX448, wit_mode)) {
        fprintf(stderr, "FATAL unsupported log_n=%u\n", log_n); return 1;
    }
    if (!h_inputs) {
        CUDA_CHECK(cudaMallocHost(&h_inputs, (size_t)cfg.n_hashes * 64u));
        for (size_t i = 0; i < (size_t)cfg.n_hashes * 64u; i++) h_inputs[i] = (uint8_t)((i * 131u + 0x42u) & 0xFFu);
    }

    rs32_tables_t T;
    if (!rs32_tables_init(&T, cfg.log_k, cfg.log_rs)) { fprintf(stderr, "FATAL rs32_tables_init\n"); return 1; }

    /* Device allocations */
    uint32_t n_k = 1u << cfg.log_k, n_rs = 1u << cfg.log_rs, n_leaves = n_rs >> 1, n_hh = cfg.n_hashes >> 7;
    uint8_t *d_inputs, *d_gbeta_lut, *d_Xd = NULL, *d_Yd = NULL;
    uint64_t *d_poly[3];
    uint8_t *d_src_l0[3], *d_src_l1[3], *d_src_h0[3], *d_src_h1[3];
    uint8_t *d_ws_l0[3],  *d_ws_l1[3],  *d_ws_h0[3],  *d_ws_h1[3];
    uint32_t *d_src_u32[3] = {NULL, NULL, NULL}, *d_ws_u32[3] = {NULL, NULL, NULL};
    uint32_t *d_tw[24], *d_tw_lo6 = NULL;
    uint8_t *d_tree;

    CUDA_CHECK(cudaMalloc(&d_inputs, (size_t)cfg.n_hashes * 64u));
    CUDA_CHECK(cudaMalloc(&d_gbeta_lut, 16u * 256u * 16u));
    CUDA_CHECK(cudaMemcpy(d_gbeta_lut, T.gbeta_to_blimb, 16u * 256u * 16u, cudaMemcpyHostToDevice));
    if (wit_mode == MITHRIL_WIT_DENSE_XY) {
        CUDA_CHECK(cudaMalloc(&d_Xd, (size_t)cfg.n_hashes * 640u));
        CUDA_CHECK(cudaMalloc(&d_Yd, (size_t)cfg.n_hashes * 640u));
    }
    for (int p = 0; p < 3; p++) {
        CUDA_CHECK(cudaMalloc(&d_poly[p], (size_t)cfg.n_hashes * 16u * 16u));
        if (use_fused_s2 == 2) {
            CUDA_CHECK(cudaMalloc(&d_src_u32[p], (size_t)n_k * 32u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_ws_u32[p],  (size_t)n_k * 32u * sizeof(uint32_t)));
        } else {
            CUDA_CHECK(cudaMalloc(&d_src_l0[p], (size_t)n_k * 32u)); CUDA_CHECK(cudaMalloc(&d_src_l1[p], (size_t)n_k * 32u));
            CUDA_CHECK(cudaMalloc(&d_src_h0[p], (size_t)n_k * 32u)); CUDA_CHECK(cudaMalloc(&d_src_h1[p], (size_t)n_k * 32u));
            CUDA_CHECK(cudaMalloc(&d_ws_l0[p],  (size_t)n_k * 32u)); CUDA_CHECK(cudaMalloc(&d_ws_l1[p],  (size_t)n_k * 32u));
            CUDA_CHECK(cudaMalloc(&d_ws_h0[p],  (size_t)n_k * 32u)); CUDA_CHECK(cudaMalloc(&d_ws_h1[p],  (size_t)n_k * 32u));
        }
    }
    for (uint32_t i = 0; i < cfg.log_rs; i++) {
        uint32_t cnt = 1u << (cfg.log_rs - 1u - i);
        CUDA_CHECK(cudaMalloc(&d_tw[i], (size_t)cnt * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpy(d_tw[i], T.tw_b32[i], (size_t)cnt * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    /* Flattened twiddle table [log_k][tw_stride] for fused 6-level upper & lower NTTs */
    uint32_t tw_stride = n_rs >> 1;
    CUDA_CHECK(cudaMalloc(&d_tw_lo6, (size_t)cfg.log_k * tw_stride * sizeof(uint32_t)));
    for (uint32_t i = 0; i < cfg.log_k; i++) {
        uint32_t cnt = 1u << (cfg.log_rs - 1u - i);
        CUDA_CHECK(cudaMemcpy(d_tw_lo6 + (size_t)i * tw_stride, T.tw_b32[i], (size_t)cnt * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_tree, (size_t)(2u * n_leaves) * 32u));

    /* Run timed Stage 1 + Stage 2 (including H2D input copy & D2H root readback!) */
    std::vector<double> t_tot(iters), t_h2d(iters), t_s1(iters), t_s2(iters);
    uint8_t got_root[32] = {0};
    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    for (int it = -2; it < iters; it++) {
        CUDA_CHECK(cudaEventRecord(e0));
        CUDA_CHECK(cudaMemcpy(d_inputs, h_inputs, (size_t)cfg.n_hashes * 64u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e1));

        k_stage1_grostl_mmo<<<n_hh, 128>>>(d_inputs, d_poly[0], d_poly[1], d_poly[2], d_Xd, d_Yd, n_hh);
        CUDA_CHECK(cudaEventRecord(e2));

        if (use_fused_s2 == 2) {
            for (int p = 0; p < 3; p++)
                k_stage2_pack_u32<<<(n_k * 8u + 255u) / 256u, 256>>>(
                    (const uint8_t *)d_poly[p], d_gbeta_lut, d_src_u32[p], n_k);
        } else {
            for (int p = 0; p < 3; p++)
                k_stage2_pack_blimb<<<(n_k * 8u + 255u) / 256u, 256>>>(
                    (const uint8_t *)d_poly[p], d_gbeta_lut, d_src_l0[p], d_src_l1[p], d_src_h0[p], d_src_h1[p], n_k);
        }
        for (uint32_t cid = 0; cid < 4u; cid++) {
            uint32_t x_coset = cid << cfg.log_k;
            if (use_fused_s2 == 2 && cfg.log_k >= 13u) {
                uint32_t n_tiles6 = n_k >> 6;
                uint32_t n_tiles7 = n_k >> 7;
                for (int p = 0; p < 3; p++) {
                    int st = (int)cfg.log_k - 1, first_pass = 1;
                    while (st >= 12) {
                        uint32_t stage_lo = (uint32_t)(st - 5);
                        k_stage2_ntt6_small_u32<<<n_tiles6, 256>>>(
                            first_pass ? d_src_u32[p] : d_ws_u32[p], d_ws_u32[p],
                            d_tw_lo6 + (size_t)stage_lo * tw_stride, tw_stride, x_coset, stage_lo);
                        first_pass = 0; st -= 6;
                    }
                    for (; st >= 7; st--) {
                        uint32_t thr = (n_k >> 1) * 32u;
                        k_stage2_ntt_lvl_coalesced_u32<<<(thr + 255u) / 256u, 256>>>(
                            first_pass ? d_src_u32[p] : d_ws_u32[p], d_tw[st], x_coset, (uint32_t)st, n_k, T.mu16);
                    }
                }
                k_stage2_ntt7_hash768_planar_u32<<<n_tiles7, 256>>>(
                    d_ws_u32[0], d_ws_u32[1], d_ws_u32[2],
                    d_tw_lo6, tw_stride, x_coset, T.mu16,
                    d_tree + (size_t)(n_leaves + (x_coset >> 1)) * 32u);
            } else if (use_fused_s2 == 1 && cfg.log_k >= 12u) {
                uint32_t n_tiles = n_k >> 6;
                for (int p = 0; p < 3; p++) {
                    int st = (int)cfg.log_k - 1;
                    int first_pass = 1;
                    while (st >= 11) {
                        uint32_t stage_lo = (uint32_t)(st - 5);
                        k_stage2_ntt6_strided_fused<<<n_tiles, 64>>>(
                            first_pass ? d_src_l0[p] : d_ws_l0[p], first_pass ? d_src_l1[p] : d_ws_l1[p],
                            first_pass ? d_src_h0[p] : d_ws_h0[p], first_pass ? d_src_h1[p] : d_ws_h1[p],
                            d_ws_l0[p], d_ws_l1[p], d_ws_h0[p], d_ws_h1[p],
                            d_tw_lo6 + (size_t)stage_lo * tw_stride, tw_stride, x_coset, stage_lo, T.mu16);
                        first_pass = 0;
                        st -= 6;
                    }
                    for (; st >= 6; st--) {
                        uint32_t thr = (n_k >> 1) * 32u;
                        k_stage2_rs32_ntt_level<<<(thr + 255u) / 256u, 256>>>(
                            d_ws_l0[p], d_ws_l1[p], d_ws_h0[p], d_ws_h1[p], d_tw[st], x_coset, (uint32_t)st, n_k, T.mu16);
                    }
                }
                k_stage2_ntt6_hash768_fused<<<n_tiles, 64>>>(
                    d_ws_l0[0], d_ws_l1[0], d_ws_h0[0], d_ws_h1[0],
                    d_ws_l0[1], d_ws_l1[1], d_ws_h0[1], d_ws_h1[1],
                    d_ws_l0[2], d_ws_l1[2], d_ws_h0[2], d_ws_h1[2],
                    d_tw_lo6, tw_stride, x_coset, T.mu16,
                    d_tree + (size_t)(n_leaves + (x_coset >> 1)) * 32u);
            } else {
                for (int p = 0; p < 3; p++) {
                    CUDA_CHECK(cudaMemcpy(d_ws_l0[p], d_src_l0[p], (size_t)n_k * 32u, cudaMemcpyDeviceToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ws_l1[p], d_src_l1[p], (size_t)n_k * 32u, cudaMemcpyDeviceToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ws_h0[p], d_src_h0[p], (size_t)n_k * 32u, cudaMemcpyDeviceToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ws_h1[p], d_src_h1[p], (size_t)n_k * 32u, cudaMemcpyDeviceToDevice));
                    for (int st = (int)cfg.log_k - 1; st >= 0; st--) {
                        uint32_t thr = (n_k >> 1) * 32u;
                        k_stage2_rs32_ntt_level<<<(thr + 255u) / 256u, 256>>>(
                            d_ws_l0[p], d_ws_l1[p], d_ws_h0[p], d_ws_h1[p], d_tw[st], x_coset, (uint32_t)st, n_k, T.mu16);
                    }
                }
                uint32_t cl = n_k >> 1;
                k_stage2_hash_coset_leaves<<<(cl + 255u) / 256u, 256>>>(
                    d_ws_l0[0], d_ws_l1[0], d_ws_h0[0], d_ws_h1[0],
                    d_ws_l0[1], d_ws_l1[1], d_ws_h0[1], d_ws_h1[1],
                    d_ws_l0[2], d_ws_l1[2], d_ws_h0[2], d_ws_h1[2],
                    d_tree + (size_t)(n_leaves + (x_coset >> 1)) * 32u, cl);
            }
        }
        uint32_t lvl = n_leaves;
        while (use_merkle_4lvl && lvl >= 16u) {
            uint32_t n_grp = lvl >> 4;
            k_merkle_reduce_4lvl<<<(n_grp + 15u) / 16u, 128>>>(
                d_tree + (size_t)lvl * 32u, d_tree + (size_t)(lvl >> 4) * 32u, n_grp);
            lvl >>= 4;
        }
        while (lvl > 1u) {
            lvl >>= 1;
            k_merkle_reduce_level<<<(lvl + 255u) / 256u, 256>>>(
                d_tree + (size_t)(2u * lvl) * 32u, d_tree + (size_t)lvl * 32u, lvl);
        }
        CUDA_CHECK(cudaMemcpy(got_root, d_tree + 32u, 32u, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaEventSynchronize(e3));

        if (it >= 0) {
            float m1, m2, m3, mt;
            CUDA_CHECK(cudaEventElapsedTime(&m1, e0, e1));
            CUDA_CHECK(cudaEventElapsedTime(&m2, e1, e2));
            CUDA_CHECK(cudaEventElapsedTime(&m3, e2, e3));
            CUDA_CHECK(cudaEventElapsedTime(&mt, e0, e3));
            t_h2d[it] = m1; t_s1[it] = m2; t_s2[it] = m3; t_tot[it] = mt;
        }
    }

    if (has_ref_root) {
        int eq = (memcmp(got_root, ref_root, 32) == 0);
        printf("[DIFF-CHECK vs CPU 9950X] commit_root: %s (%02x%02x%02x%02x...%02x%02x)\n",
               eq ? "BIT-EXACT PASS (32/32 B)" : "FAIL!",
               got_root[0], got_root[1], got_root[2], got_root[3], got_root[30], got_root[31]);
        if (!eq) return 1;
    }
    std::sort(t_tot.begin(), t_tot.end()); std::sort(t_h2d.begin(), t_h2d.end());
    std::sort(t_s1.begin(), t_s1.end());   std::sort(t_s2.begin(), t_s2.end());
    int mid = iters / 2, p95 = (iters * 95) / 100; if (p95 >= iters) p95 = iters - 1;
    size_t free_b = 0, tot_b = 0; CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    printf("[GPU Stage 1+2 | RS%u N=%u | %s | Wit=%s]\n",
           cfg.log_rs, cfg.n_hashes, cfg.profile_label,
           wit_mode == MITHRIL_WIT_DENSE_XY ? "DENSE_XY" : "REGEN_XY");
    printf("  Host->CommitRoot: p50=%6.3f ms (p95=%6.3f ms) | H2D=%.3f | S1=%.3f | S2=%.3f ms | VRAM Used=%.1f MiB\n",
           t_tot[mid], t_tot[p95], t_h2d[mid], t_s1[mid], t_s2[mid],
           (double)(tot_b - free_b) / (1024.0 * 1024.0));
    rs32_tables_free(&T);
    return 0;
}
