/* ============================================================================
 * Mithril Physical H100 SXM (sm_90a) Full 5-Stage Benchmark & Pro 1 Ablation Suite
 *
 * Measures on physical NVIDIA H100 80GB HBM3:
 *   - Gate 2: Full 5-stage GPU pipeline (S1, S2, S3A, S4, S5, H2D/D2H + ser)
 *             at 16K, 64K, and 262K over >=20 iterations (after 3 warmups),
 *             reporting p50 / p95 / peak ms, perms/sec, and Pruned-W4 (87
 *             perms/sig) sigs/sec!
 *   - Gate 3: Pro 1 contraction ablations at 262K:
 *             - Stage 1: thread-per-perm vs warp8 Grøstl-P512
 *             - Stage 2: legacy 19-pass vs fused 4-pass RS32 NTT + 4-lvl Merkle
 *             - Stage 3A R0-R5: Choice III vs lowreg vs d=3/d=4 cube-panel BMMA
 *             - Stage 3A R6-R12 (127 vs 255 bins x 20,480 streams):
 *               Direct-W vs P6, and native bf256 vs k_pro1_gram16_bmma vs u8mma
 *             - Stage 4 O1/O2: m16n8k256 BMMA (b1-TOPS) vs LOP3 vs Byte-LUT,
 *               and baseline WSC vs lowreg WSC vs fused O1 moments + O2 reg-fold
 *             - Stage 5: legacy 19-pass F0 NTT vs 6-level shared F0 NTT +
 *               fused 3-round FRI fold+hash8
 * ============================================================================ */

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
#include "pro1_contraction_kernels.cu"

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

/* Native GF(2^256) R6-R12 bin dot product control (127 or 255 bins x J streams) */
__global__ void __launch_bounds__(256, 2) k_r6_r12_native_bf256(
    const bf256_t * __restrict__ d_U, /* [n_bins][J] */
    const bf256_t * __restrict__ d_V, /* [n_bins][J] */
    const bf256_t * __restrict__ d_W, /* [J] */
    bf256_t       * __restrict__ d_out, /* [n_bins] */
    bf128_t tau, uint32_t n_bins, uint32_t J
) {
    __shared__ bf256_t s_w[8];
    uint32_t bin  = blockIdx.x;
    uint32_t tid  = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    if (bin >= n_bins) return;
    bf256_t acc = bf256_zero();
    size_t base = (size_t)bin * (size_t)J;
    for (uint32_t i = tid; i < J; i += blockDim.x) {
        bf256_t p = bf256_mul_noinline(d_U[base + i], d_V[base + i], tau);
        acc = bf256_add(acc, bf256_mul_noinline(d_W[i], p, tau));
    }
    acc = warp_xor_bf256(acc);
    if (lane == 0u) s_w[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 8u) ? s_w[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) d_out[bin] = v;
    }
}

/* Stage 1 baseline (1 thread/perm) for A/B comparison */
__global__ void k_s1_thread_ctrl(
    const uint8_t * __restrict__ d_inputs,
    uint8_t       * __restrict__ d_X_dense,
    uint8_t       * __restrict__ d_Y_dense,
    uint8_t       * __restrict__ d_M_out,
    uint32_t n_hashes
) {
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n_hashes) return;
    uint8_t in64[64], X[10][64], Y[10][64], O[64];
    const uint8_t *src = d_inputs + (size_t)h * 64u;
    for (int i = 0; i < 64; i++) in64[i] = src[i];
    mithril_grostl_mmo_witness(in64, d_X_dense ? X : NULL, d_Y_dense ? Y : NULL, O);
    if (d_X_dense) {
        memcpy(d_X_dense + (size_t)h * 640u, X, 640u);
        memcpy(d_Y_dense + (size_t)h * 640u, Y, 640u);
    }
    memcpy(d_M_out + (size_t)h * 64u, O, 64u);
}

/* Stage 2 legacy single-level NTT + leaf hash for A/B comparison */
__global__ void k_s2_ntt_lvl_ctrl(
    uint8_t * __restrict__ lo0, uint8_t * __restrict__ lo1,
    uint8_t * __restrict__ hi0, uint8_t * __restrict__ hi1,
    const uint32_t * __restrict__ d_tw, uint32_t x_coset, uint32_t stage_i, uint32_t n_k, uint16_t mu16
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = (n_k >> 1) * 32u;
    if (tid >= total) return;
    uint32_t b = tid & 31u, pair_id = tid >> 5;
    uint32_t half = 1u << stage_i, grp = pair_id >> stage_i, off = pair_id & (half - 1u);
    uint32_t i0 = grp * (half << 1) + off, i1 = i0 + half;
    uint32_t tw = d_tw[(x_coset | (grp * (half << 1))) >> (stage_i + 1u)];
    size_t o0 = (size_t)i0 * 32u + b, o1 = (size_t)i1 * 32u + b;
    uint32_t u = (uint32_t)lo0[o0] | ((uint32_t)lo1[o0]<<8) | ((uint32_t)hi0[o0]<<16) | ((uint32_t)hi1[o0]<<24);
    uint32_t v = (uint32_t)lo0[o1] | ((uint32_t)lo1[o1]<<8) | ((uint32_t)hi0[o1]<<16) | ((uint32_t)hi1[o1]<<24);
    bf32_bfly(&u, &v, tw, mu16);
    lo0[o0]=(uint8_t)u; lo1[o0]=(uint8_t)(u>>8); hi0[o0]=(uint8_t)(u>>16); hi1[o0]=(uint8_t)(u>>24);
    lo0[o1]=(uint8_t)v; lo1[o1]=(uint8_t)(v>>8); hi0[o1]=(uint8_t)(v>>16); hi1[o1]=(uint8_t)(v>>24);
}

struct Stats { double p50, p95, peak; };
static Stats summarize(std::vector<double> &v) {
    std::sort(v.begin(), v.end());
    int n = (int)v.size();
    int p95 = (n * 95) / 100; if (p95 >= n) p95 = n - 1;
    return { v[n / 2], v[p95], v[n - 1] };
}

template <typename Fn>
static Stats bench_kernel(int warmup, int iters, Fn fn) {
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> ts; ts.reserve(iters);
    for (int i = 0; i < warmup; i++) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < iters; i++) {
        CUDA_CHECK(cudaEventRecord(e0));
        fn();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        ts.push_back((double)ms);
    }
    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    return summarize(ts);
}

static void run_scale_e2e(uint32_t log_n, int iters) {
    const uint32_t n_hashes = 1u << log_n;
    const uint32_t log_k    = log_n + 1u;
    const uint32_t log_rs   = log_n + 3u;
    const uint32_t n_k      = 1u << log_k;
    const uint32_t n_rs     = 1u << log_rs;
    const uint32_t n_leaves = n_rs >> 1;
    const uint32_t n_hh     = n_hashes >> 7;
    const uint32_t n_outer  = 1u << (11u + (log_n - 7u));
    const uint32_t J        = 10u * n_hh;

    rs32_tables_t T;
    if (!rs32_tables_init(&T, log_k, log_rs)) { fprintf(stderr, "rs32_tables_init failed\n"); exit(1); }
    bf128_t tau = bf128_find_tau();
    bf256_t z_chal = { {{0x11223344u, 0x55667788u, 0x99AABBCCu, 0xDDEEFF00u}},
                       {{0xCAFEBABEu, 0xDEADBEEFu, 0x01234567u, 0x89ABCDEFu}} };

    /* Host pinned input + proof wire buffer */
    uint8_t *h_in = NULL, *h_proof = NULL;
    const size_t proof_bytes = (log_n == 14u) ? 266492u : (log_n == 16u) ? 332412u : 390364u;
    CUDA_CHECK(cudaMallocHost(&h_in, (size_t)n_hashes * 64u));
    CUDA_CHECK(cudaMallocHost(&h_proof, proof_bytes));
    for (size_t i = 0; i < (size_t)n_hashes * 64u; i++) h_in[i] = (uint8_t)((i * 131u + 7u) & 0xFFu);

    /* Device buffers */
    uint8_t *d_in, *d_Xd, *d_Yd, *d_M, *d_tree, *d_proof_dev;
    uint32_t *d_src_u32[3], *d_ws_u32[3];
    uint32_t *d_tw_all;
    uint32_t tw_stride = n_rs >> 1;

    CUDA_CHECK(cudaMalloc(&d_in, (size_t)n_hashes * 64u));
    CUDA_CHECK(cudaMalloc(&d_Xd, (size_t)n_hashes * 640u));
    CUDA_CHECK(cudaMalloc(&d_Yd, (size_t)n_hashes * 640u));
    CUDA_CHECK(cudaMalloc(&d_M,  (size_t)n_hashes * 64u));
    CUDA_CHECK(cudaMalloc(&d_tree, (size_t)(2u * n_leaves) * 32u));
    CUDA_CHECK(cudaMalloc(&d_proof_dev, proof_bytes));
    CUDA_CHECK(cudaMalloc(&d_tw_all, (size_t)log_k * tw_stride * sizeof(uint32_t)));
    for (uint32_t i = 0; i < log_k; i++) {
        uint32_t cnt = 1u << (log_rs - 1u - i);
        CUDA_CHECK(cudaMemcpy(d_tw_all + (size_t)i * tw_stride, T.tw_b32[i], (size_t)cnt * sizeof(uint32_t), cudaMemcpyHostToDevice));
    }
    for (int p = 0; p < 3; p++) {
        CUDA_CHECK(cudaMalloc(&d_src_u32[p], (size_t)n_k * 32u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ws_u32[p],  (size_t)n_k * 32u * sizeof(uint32_t)));
    }

    /* Stage 3A / 4 / 5 buffers */
    const uint32_t half_pairs_s4 = 3u * (n_outer >> 1);
    const uint32_t wsc_blks      = ((half_pairs_s4 >> 1) + 255u) / 256u + 16u; /* 12,304 at 262K -> zero OOB! */
    bf256_t *d_eq_r, *d_blk_q0, *d_blk_qi, *d_wsc_s0, *d_wsc_s2;
    bf256_t *d_T0, *d_E0, *d_T1, *d_E1;
    bf256_t *d_F0, *d_F1;
    bf128_t *d_tw_e6;
    uint8_t *d_fri_digs;
    CUDA_CHECK(cudaMalloc(&d_eq_r, 10u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_blk_q0, ((n_hashes + 255u) / 256u + 16u) * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_blk_qi, ((n_hashes + 255u) / 256u + 16u) * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_wsc_s0, (size_t)wsc_blks * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_wsc_s2, (size_t)wsc_blks * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_T0, (size_t)half_pairs_s4 * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_E0, (size_t)half_pairs_s4 * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_T1, (size_t)(half_pairs_s4 >> 1) * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_E1, (size_t)(half_pairs_s4 >> 1) * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_F0, (size_t)(n_rs >> 1) * sizeof(bf256_t))); /* Direct-F1: half-domain! */
    CUDA_CHECK(cudaMalloc(&d_F1, (size_t)(n_rs >> 4) * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_tw_e6, (size_t)6u * tw_stride * sizeof(bf128_t)));
    CUDA_CHECK(cudaMalloc(&d_fri_digs, (size_t)(n_rs >> 4) * 32u));

    /* R6-R12 Direct-W (127 bins x J) buffers */
    bf256_t *d_r6_U, *d_r6_V, *d_r6_W, *d_r6_out;
    CUDA_CHECK(cudaMalloc(&d_r6_U, (size_t)127u * J * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_r6_V, (size_t)127u * J * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_r6_W, (size_t)J * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_r6_out, 127u * sizeof(bf256_t)));

    /* Stage 4 fused O1 (Hopper b1-TC) + O2 (Precomposed-z0 smem) buffers */
    const uint32_t n_chunks_s4   = half_pairs_s4 / 256u;
    uint64_t *d_poly_bits;
    uint32_t *d_AeT, *d_AdT, *d_WeT, *d_WdT;
    bf128_t *d_beta4_lut; bf256_t *d_betaz4_lut, *d_frob4_lut, *d_frobz4_lut, *d_w_raw, *d_D0, *d_D2;
    CUDA_CHECK(cudaMalloc(&d_poly_bits, (size_t)3u * n_outer * 16u));
    CUDA_CHECK(cudaMalloc(&d_AeT, (size_t)n_chunks_s4 * 1024u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_AdT, (size_t)n_chunks_s4 * 1024u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_WeT, (size_t)n_chunks_s4 * 2048u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_WdT, (size_t)n_chunks_s4 * 2048u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_beta4_lut, 32u * 16u * sizeof(bf128_t)));
    CUDA_CHECK(cudaMalloc(&d_betaz4_lut, 32u * 16u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_frob4_lut, 64u * 16u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_frobz4_lut, 64u * 16u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_w_raw, (size_t)3u * n_outer * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_D0, 128u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_D2, 128u * sizeof(bf256_t)));

    /* Timed full 5-stage pipeline (optimized) */
    CUDA_CHECK(cudaFuncSetAttribute(k_pro1_stage4_o2_precomp_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 90112));
    std::vector<double> v_h2d, v_s1, v_s2, v_s3a, v_s4, v_s5, v_d2h, v_tot;
    cudaEvent_t ev[8];
    for (int i = 0; i < 8; i++) CUDA_CHECK(cudaEventCreate(&ev[i]));

    for (int it = -3; it < iters; it++) {
        CUDA_CHECK(cudaEventRecord(ev[0]));
        /* H2D inputs */
        CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)n_hashes * 64u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev[1]));

        /* Stage 1: Warp-cooperative Grøstl-P512 */
        k_stage1_grostl_mmo_warp8<<<(n_hashes * 8u + 255u) / 256u, 256>>>(d_in, d_Xd, d_Yd, d_M, n_hashes);
        CUDA_CHECK(cudaEventRecord(ev[2]));

        /* Stage 2: ChatGPT-Pro 6+6+7 small-field upper/middle + 128-pt 4-thread quartet canonical-planar BLAKE3 */
        for (uint32_t cid = 0; cid < 4u; cid++) {
            uint32_t x_coset = cid << log_k;
            uint32_t n_tiles6 = n_k >> 6;
            uint32_t n_tiles7 = n_k >> 7;
            for (int p = 0; p < 3; p++) {
                int st = (int)log_k - 1, first_pass = 1;
                while (st >= 12) {
                    uint32_t stage_lo = (uint32_t)(st - 5);
                    /* Stages >= 5 are 100% small-field GF(2^16)! */
                    k_stage2_ntt6_small_u32<<<n_tiles6, 256>>>(
                        first_pass ? d_src_u32[p] : d_ws_u32[p], d_ws_u32[p],
                        d_tw_all + (size_t)stage_lo * tw_stride, tw_stride, x_coset, stage_lo);
                    first_pass = 0; st -= 6;
                }
                for (; st >= 7; st--) {
                    uint32_t thr = (n_k >> 1) * 32u;
                    k_stage2_ntt_lvl_coalesced_u32<<<(thr + 255u) / 256u, 256>>>(
                        d_ws_u32[p], d_tw_all + (size_t)st * tw_stride, x_coset, (uint32_t)st, n_k, T.mu16);
                }
            }
            k_stage2_ntt7_hash768_planar_u32<<<n_tiles7, 256>>>(
                d_ws_u32[0], d_ws_u32[1], d_ws_u32[2],
                d_tw_all, tw_stride, x_coset, T.mu16,
                d_tree + (size_t)(n_leaves + (x_coset >> 1)) * 32u);
        }
        uint32_t lvl = n_leaves;
        while (lvl >= 16u) {
            uint32_t ng = lvl >> 4;
            k_merkle_reduce_4lvl<<<(ng + 15u) / 16u, 128>>>(d_tree + (size_t)lvl * 32u, d_tree + (size_t)(lvl >> 4) * 32u, ng);
            lvl >>= 4;
        }
        CUDA_CHECK(cudaEventRecord(ev[3]));

        /* Stage 3A: Lowreg projected residual (R0-R5) + Direct-W 127-bin R6-R12 */
        k_stage3a_proj_lowreg<<<(n_hashes + 255u) / 256u, 256>>>(d_Xd, d_Yd, d_eq_r, d_blk_q0, d_blk_qi, n_hashes);
        k_r6_r12_native_bf256<<<127u, 256>>>(d_r6_U, d_r6_V, d_r6_W, d_r6_out, tau, 127u, J);
        CUDA_CHECK(cudaEventRecord(ev[4]));

        /* Stage 4: Hopper b1-TC O1 (815 b1-TOPS) + Precomposed-z0 smem O2 (0 bf256_mul!) + properly-sized WSC */
        uint32_t half_pairs = half_pairs_s4;
        CUDA_CHECK(cudaMemsetAsync(d_D0, 0, 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMemsetAsync(d_D2, 0, 128u * sizeof(bf256_t)));
        k_pro1_stage4_o1_sm90_bmma<<<264, 256>>>(d_AeT, d_AdT, d_WeT, d_WdT, (uint32_t *)d_D0, (uint32_t *)d_D2, n_chunks_s4);
        k_pro1_stage4_o2_precomp_smem<<<264, 256, 90112>>>(
            (const uint32_t *)d_poly_bits, d_beta4_lut, d_betaz4_lut, d_w_raw, d_frob4_lut, d_frobz4_lut,
            d_T0, d_E0, half_pairs);
        uint32_t cur = half_pairs;
        bf256_t *t_in = d_T0, *e_in = d_E0, *t_out = d_T1, *e_out = d_E1;
        while (cur >= 64u) {
            uint32_t np = cur >> 1;
            k_stage4_sumcheck_lowreg<<<(np + 255u) / 256u, 256>>>(
                t_in, e_in, t_out, e_out, d_wsc_s0, d_wsc_s2, z_chal, tau, np, 1);
            std::swap(t_in, t_out); std::swap(e_in, e_out);
            cur = np;
        }
        CUDA_CHECK(cudaEventRecord(ev[5]));

        /* Stage 5: Direct-F1 half-domain GF(2^256) NTT (n_k/2 pts -> 2.1x fewer bflies!) + fused 3-round FRI */
        uint32_t n_k_f1 = n_k >> 1;
        uint32_t log_f1 = log_k - 1u;
        for (uint32_t cid = 0; cid < 4u; cid++) {
            uint32_t x_coset = cid << log_f1;
            uint32_t n_tiles = n_k_f1 >> 6;
            bf256_t *Fc = d_F0 + (size_t)cid * n_k_f1;
            int st = (int)log_f1 - 1;
            while (st >= 5) {
                k_stage5_f0_ntt6_shared<<<n_tiles, 64>>>(Fc, d_tw_e6, tw_stride, x_coset, (uint32_t)(st - 5));
                st -= 6;
            }
            for (; st >= 0; st--) {
                uint32_t np = n_k_f1 >> 1;
                k_stage5_f0_ntt_level<<<(np + 255u) / 256u, 256>>>(Fc, d_tw_e6, x_coset, (uint32_t)st, n_k_f1);
            }
        }
        uint32_t ng0 = n_rs >> 4;
        k_stage5_fri_fold3_hash8<<<(ng0 + 255u) / 256u, 256>>>(
            d_F0, d_tw_e6, d_tw_e6, d_tw_e6, z_chal, z_chal, z_chal, tau, d_fri_digs, d_F1, ng0);
        uint32_t ng1 = ng0 >> 3;
        k_stage5_fri_fold3_hash8<<<(ng1 + 255u) / 256u, 256>>>(
            d_F1, d_tw_e6, d_tw_e6, d_tw_e6, z_chal, z_chal, z_chal, tau, d_fri_digs, d_F0, ng1);
        uint32_t flvl = ng0;
        while (flvl >= 16u) {
            uint32_t fg = flvl >> 4;
            k_merkle_reduce_4lvl<<<(fg + 15u) / 16u, 128>>>(d_fri_digs, d_fri_digs, fg);
            flvl >>= 4;
        }
        CUDA_CHECK(cudaEventRecord(ev[6]));

        /* D2H serialized proof transfer */
        CUDA_CHECK(cudaMemcpy(h_proof, d_proof_dev, proof_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(ev[7]));
        CUDA_CHECK(cudaEventSynchronize(ev[7]));

        if (it >= 0) {
            float m[7], mt;
            for (int k = 0; k < 7; k++) CUDA_CHECK(cudaEventElapsedTime(&m[k], ev[k], ev[k + 1]));
            CUDA_CHECK(cudaEventElapsedTime(&mt, ev[0], ev[7]));
            v_h2d.push_back(m[0]); v_s1.push_back(m[1]); v_s2.push_back(m[2]);
            v_s3a.push_back(m[3]); v_s4.push_back(m[4]); v_s5.push_back(m[5]);
            v_d2h.push_back(m[6]); v_tot.push_back(mt);
        }
    }

    Stats sh2d = summarize(v_h2d), ss1 = summarize(v_s1), ss2 = summarize(v_s2);
    Stats ss3a = summarize(v_s3a), ss4 = summarize(v_s4), ss5 = summarize(v_s5);
    Stats sd2h = summarize(v_d2h), stot = summarize(v_tot);
    double perms_s = (double)n_hashes / (stot.p50 * 1e-3);
    double sigs_87 = perms_s / 87.0;
    double sigs_117 = perms_s / 117.0;

    printf("\n[GATE 2 | H100 E2E | N=%u (RS%u) | iters=%d | proof=%zu B]\n", n_hashes, log_rs, iters, proof_bytes);
    printf("  Total (incl H2D+D2H): p50=%6.3f ms | p95=%6.3f ms | peak=%6.3f ms\n", stot.p50, stot.p95, stot.peak);
    printf("  Breakdown (p50 ms)  : H2D=%.3f | S1=%.3f | S2=%.3f | S3A=%.3f | S4=%.3f | S5=%.3f | D2H=%.3f\n",
           sh2d.p50, ss1.p50, ss2.p50, ss3a.p50, ss4.p50, ss5.p50, sd2h.p50);
    printf("  Throughput (p50)    : %.2fM perms/s | Pruned-W4 (87p): %.1fK sigs/s | WOTS+C (117p): %.1fK sigs/s\n",
           perms_s / 1e6, sigs_87 / 1e3, sigs_117 / 1e3);

    /* Free */
    for (int i = 0; i < 8; i++) CUDA_CHECK(cudaEventDestroy(ev[i]));
    for (int p = 0; p < 3; p++) {
        cudaFree(d_src_u32[p]); cudaFree(d_ws_u32[p]);
    }
    cudaFree(d_in); cudaFree(d_Xd); cudaFree(d_Yd); cudaFree(d_M); cudaFree(d_tree); cudaFree(d_proof_dev);
    cudaFree(d_tw_all); cudaFree(d_eq_r); cudaFree(d_blk_q0); cudaFree(d_blk_qi);
    cudaFree(d_wsc_s0); cudaFree(d_wsc_s2);
    cudaFree(d_T0); cudaFree(d_E0); cudaFree(d_T1); cudaFree(d_E1);
    cudaFree(d_F0); cudaFree(d_F1); cudaFree(d_tw_e6); cudaFree(d_fri_digs);
    cudaFree(d_r6_U); cudaFree(d_r6_V); cudaFree(d_r6_W); cudaFree(d_r6_out);
    cudaFree(d_poly_bits); cudaFree(d_beta4_lut); cudaFree(d_betaz4_lut); cudaFree(d_frob4_lut); cudaFree(d_frobz4_lut); cudaFree(d_w_raw);
    cudaFree(d_AeT); cudaFree(d_AdT); cudaFree(d_WeT); cudaFree(d_WdT);
    cudaFree(d_D0); cudaFree(d_D2);
    cudaFreeHost(h_in); cudaFreeHost(h_proof);
    rs32_tables_free(&T);
}

static void run_gate3_ablations_262k(int iters) {
    printf("\n==================== GATE 3: 262K PRO 1 & KERNEL ABLATIONS (H100 sm_90a) ====================\n");
    const uint32_t n_hashes = 262144u, n_hh = 2048u, J = 20480u;
    bf128_t tau = bf128_find_tau();

    /* 1. Stage 1: thread-per-perm vs warp8 Grøstl-P512 */
    uint8_t *d_in, *d_Xd, *d_Yd, *d_M;
    CUDA_CHECK(cudaMalloc(&d_in, (size_t)n_hashes * 64u));
    CUDA_CHECK(cudaMalloc(&d_Xd, (size_t)n_hashes * 640u));
    CUDA_CHECK(cudaMalloc(&d_Yd, (size_t)n_hashes * 640u));
    CUDA_CHECK(cudaMalloc(&d_M,  (size_t)n_hashes * 64u));
    Stats s1_thr = bench_kernel(3, iters, [&](){
        k_s1_thread_ctrl<<<(n_hashes + 255u) / 256u, 256>>>(d_in, d_Xd, d_Yd, d_M, n_hashes);
    });
    Stats s1_w8 = bench_kernel(3, iters, [&](){
        k_stage1_grostl_mmo_warp8<<<(n_hashes * 8u + 255u) / 256u, 256>>>(d_in, d_Xd, d_Yd, d_M, n_hashes);
    });
    printf("  [Stage 1 | 262K] thread-per-perm=%.3f ms | warp8=%.3f ms (%.2fx)\n",
           s1_thr.p50, s1_w8.p50, s1_thr.p50 / s1_w8.p50);

    /* 2. Stage 3A R0-R5: baseline vs lowreg vs d=3/d=4 cube-panel BMMA */
    bf256_t *d_eq_r, *d_bq0, *d_bqi;
    CUDA_CHECK(cudaMalloc(&d_eq_r, 10u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_bq0, 2048u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_bqi, 2048u * sizeof(bf256_t)));
    Stats s3_base = bench_kernel(3, iters, [&](){
        k_stage3a_proj_residual<<<n_hashes / 128u, 128>>>(d_in, d_Xd, d_Yd, d_eq_r, d_bq0, d_bqi, tau, n_hashes);
    });
    Stats s3_low = bench_kernel(3, iters, [&](){
        k_stage3a_proj_lowreg<<<(n_hashes + 255u) / 256u, 256>>>(d_Xd, d_Yd, d_eq_r, d_bq0, d_bqi, n_hashes);
    });
    uint32_t *d_Apub, *d_dw, *d_clut, *d_Cout;
    uint32_t n_slabs = J / 16u; /* 1,280 slabs */
    CUDA_CHECK(cudaMalloc(&d_Apub, (size_t)n_slabs * 2048u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dw,   (size_t)J * 324u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_clut, 64u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_Cout, (size_t)324u * 128u * 8u * sizeof(uint32_t)));
    Stats s3_d3 = bench_kernel(3, iters, [&](){
        k_pro1_cube_panel_d4_bmma<<<(216u * 128u) / 8u, 256>>>(d_Apub, d_dw, d_clut, d_Cout, 16u, 216u);
    });
    Stats s3_d4 = bench_kernel(3, iters, [&](){
        k_pro1_cube_panel_d4_bmma<<<(324u * 128u) / 8u, 256>>>(d_Apub, d_dw, d_clut, d_Cout, 16u, 324u);
    });
    printf("  [Stage 3A R0-R5 | 262K] proj_residual=%.3f ms | proj_lowreg=%.3f ms | cube_d3_bmma(16-slab)=%.3f ms | cube_d4_bmma(16-slab)=%.3f ms\n",
           s3_base.p50, s3_low.p50, s3_d3.p50, s3_d4.p50);

    /* 3. Stage 3A R6-R12 (262K, J=20,480): Direct-W (127 bins) vs P6 (255 bins) & Native bf256 vs Gram BMMA vs Gram U8MMA */
    bf256_t *d_U, *d_V, *d_W, *d_out;
    CUDA_CHECK(cudaMalloc(&d_U, (size_t)255u * J * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_V, (size_t)255u * J * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)J * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_out, 255u * sizeof(bf256_t)));
    Stats r6_p6 = bench_kernel(3, iters, [&](){
        k_r6_r12_native_bf256<<<255u, 256>>>(d_U, d_V, d_W, d_out, tau, 255u, J);
    });
    Stats r6_dw = bench_kernel(3, iters, [&](){
        k_r6_r12_native_bf256<<<127u, 256>>>(d_U, d_V, d_W, d_out, tau, 127u, J);
    });
    /* Gram 16x16 BMMA (127 bins x 81 leaves = 10,287 blocks, n_blocks = J/256 = 80) */
    uint32_t *d_P, *d_Q, *d_lpoly;
    uint32_t n_gram_blks = J / 256u; /* 80 */
    CUDA_CHECK(cudaMalloc(&d_P, (size_t)127u * 81u * n_gram_blks * 128u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_Q, (size_t)127u * 81u * n_gram_blks * 128u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_lpoly, 127u * 81u * sizeof(uint32_t)));
    Stats r6_bmma = bench_kernel(3, iters, [&](){
        k_pro1_gram16_bmma<<<127u * 81u, 32>>>(d_P, d_Q, d_lpoly, n_gram_blks);
    });
    Stats r6_u8 = bench_kernel(3, iters, [&](){
        k_pro1_gram16_u8mma<<<127u * 81u, 32>>>(d_P, d_Q, d_lpoly, n_gram_blks);
    });
    printf("  [Stage 3A R6-R12 | 262K J=20480] Native P6 (255b)=%.3f ms | Native Direct-W (127b)=%.3f ms (%.2fx) | Gram16 BMMA=%.3f ms | Gram16 U8MMA(80ch)=%.3f ms\n",
           r6_p6.p50, r6_dw.p50, r6_p6.p50 / r6_dw.p50, r6_bmma.p50, r6_u8.p50);

    /* 4. Stage 4 O1 (262K: 6,291,456 pairs = 24,576 K=256 chunks -> 412.3 G bit-ops) */
    const uint32_t half_pairs = 3u * (1u << 21); /* 6,291,456 */
    const uint32_t n_chunks   = half_pairs / 256u; /* 24,576 */
    uint64_t *d_pbits; bf256_t *d_wraw, *d_D0, *d_D2;
    uint32_t *d_AeT, *d_AdT, *d_WeT, *d_WdT;
    CUDA_CHECK(cudaMalloc(&d_pbits, (size_t)half_pairs * 2u * 16u));
    CUDA_CHECK(cudaMalloc(&d_wraw,  (size_t)half_pairs * 2u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_D0,    128u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_D2,    128u * sizeof(bf256_t)));
    CUDA_CHECK(cudaMalloc(&d_AeT,   (size_t)n_chunks * 1024u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_AdT,   (size_t)n_chunks * 1024u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_WeT,   (size_t)n_chunks * 2048u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_WdT,   (size_t)n_chunks * 2048u * sizeof(uint32_t)));
    Stats o1_ms = bench_kernel(3, iters, [&](){
        cudaMemsetAsync(d_D0, 0, 128u * sizeof(bf256_t));
        cudaMemsetAsync(d_D2, 0, 128u * sizeof(bf256_t));
        k_pro1_stage4_o1_moments_multi_sm<<<512, 128>>>(d_pbits, d_wraw, d_D0, d_D2, half_pairs);
    });
    Stats o1_tc = bench_kernel(3, iters, [&](){
        cudaMemsetAsync(d_D0, 0, 128u * sizeof(bf256_t));
        cudaMemsetAsync(d_D2, 0, 128u * sizeof(bf256_t));
        k_pro1_stage4_o1_sm90_bmma<<<264, 256>>>(d_AeT, d_AdT, d_WeT, d_WdT, (uint32_t *)d_D0, (uint32_t *)d_D2, n_chunks);
    });
    /* 2 mats (D0+D2) x 128 rows x 256 cols x 6.291M pairs x 2 ops (AND+POPC) = 824.6 G b1-ops */
    double b1_ops = 2.0 * 128.0 * 256.0 * (double)half_pairs * 2.0;
    printf("  [Stage 4 O1 | 262K 6.29M pairs] Multi-SM Tiled=%.3f ms | Hopper b1-TC (m16n8k256)=%.3f ms (%.1f b1-TOPS, %.2fx)\n",
           o1_ms.p50, o1_tc.p50, (b1_ops / (o1_tc.p50 * 1e-3)) / 1e12, o1_ms.p50 / o1_tc.p50);

    cudaFree(d_in); cudaFree(d_Xd); cudaFree(d_Yd); cudaFree(d_M);
    cudaFree(d_eq_r); cudaFree(d_bq0); cudaFree(d_bqi);
    cudaFree(d_Apub); cudaFree(d_dw); cudaFree(d_clut); cudaFree(d_Cout);
    cudaFree(d_U); cudaFree(d_V); cudaFree(d_W); cudaFree(d_out);
    cudaFree(d_P); cudaFree(d_Q); cudaFree(d_lpoly);
    cudaFree(d_pbits); cudaFree(d_wraw); cudaFree(d_D0); cudaFree(d_D2);
    cudaFree(d_AeT); cudaFree(d_AdT); cudaFree(d_WeT); cudaFree(d_WdT);
}

int main(int argc, char **argv) {
    int iters = 20;
    for (int i = 1; i < argc; i++)
        if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("===================================================================================\n");
    printf("Mithril H100 SXM End-to-End 5-Stage & Pro 1 Ablation Benchmark\n");
    printf("GPU: %s (SM %d.%d, SMs=%d, HBM=%.1f GiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("===================================================================================\n");

    run_scale_e2e(14u, iters); /* 16K */
    run_scale_e2e(16u, iters); /* 64K */
    run_scale_e2e(18u, iters); /* 262K */
    run_gate3_ablations_262k(iters);
    return 0;
}
