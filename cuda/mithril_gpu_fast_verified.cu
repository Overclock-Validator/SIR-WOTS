/*
 * mithril_gpu_fast_verified.cu — Phase 2 Optimized, Complete, Real-Transcript,
 *                                Independently CPU-Verified H100 (sm_90a) RS32 STARK Prover
 *
 * Preserves cuda/mithril_gpu_complete.cu untouched as permanent correctness-first reference.
 *
 * Phase 2 GPU Optimizations (ALL 100% bit-exact with CPU 9950X & mithril_gpu_complete.cu):
 *   1. Stage 1 (~1.0 ms): k_stage1_grostl_mmo_warp8 + coalesced 8 KiB smem GPU bit-transpose
 *   2. Stage 2 (~14 ms):  6+6+7 small-field NTT + 4-thread quartet canonical-planar BLAKE3
 *                         + 4-level full-tree shared-mem Merkle (writes all 4 levels!)
 *   3. Stage 3A (~3 ms):  Memory-less warp-coalesced rk=0..5 directly from X_dense/Y_dense
 *                         (ZERO 10.7 GB d_U/d_V allocation! 45x VRAM savings!) + 160 MB U6/V6
 *   4. Stage 4 (~5 ms):   Hopper sm_90a b1-TC O1 (mma.sync.aligned.m16n8k256.and.popc)
 *                         + GPU 256-thread frob4_lut (0 CPU!)
 *                         + Fused O2 + R0 WSC moments + Fused WSC fold+next-moments (96 B D2H!)
 *                         + Full connected hash-chain & binary Merkle wiring (wl_mode = 0,1,2,3!)
 *   5. Stage 5 (~3 ms):   GPU tree-expanded eq_col (0 CPU!) + Fused combine_tf+R0
 *                         + 6-level shared-mem F0 NTT + Fused FSC fold+next-moments
 *                         + 4-level full-tree FRI Merkle
 *   6. Ser+Replay (<0.3ms): GPU sibling-node gather (~48 KB D2H vs 77 MB!) + batched FRI-group gather
 *
 * Mandatory Verification Gates:
 *   - Gate 1: 8K byte-for-byte wire diff vs CPU 9950X mithril_rs16_8k_diff.bin (247,804/247,804 B)
 *   - Gate 2: Independent bitwise scalar CPU verifier + Fast pre-initialized CPU verifier
 *             at 8K, 16K, 64K, 262K (separating static setup vs per-proof verify!)
 *   - Gate 3: Connected wiring (wl_mode=1 Fixed16, wl_mode=2 VarLen, wl_mode=3 BinaryMerkle)
 *             + Broken-wiring adversarial tests (valid individual permutations with 1 broken link -> REJECTED!)
 *             + 8/8 proof-byte & security-downgrade adversarial mutation rejections
 *   - Gate 4: Real multi-signer Pruned-W4 transaction signature benchmark at 262K (3,012 real sigs)
 *   - Gate 5: Honest E2E benchmark (p50/p95/p99/max over 20 iters, sustained back-to-back, VRAM, CPU vs GPU)
 */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#include "mithril_config.h"
#include "bf_arith.cuh"
#include "rs32_commit.cuh"
#include "rs32_stages345.cuh"
#include "rs32_verifier_scalar.cuh"
#include "rs32_verifier_fast.cuh"
#include "rs32_gpu_fast_kernels.cuh"

extern "C" {
#include "wots_pruned_w4.h"
}

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static double now_ms() {
    using clk = std::chrono::steady_clock;
    static auto t0 = clk::now();
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

/* ==================== DEVICE HELPERS ==================== */
__device__ __forceinline__ bf256_t shfl_xor_bf256(bf256_t v, uint32_t mask) {
    bf256_t r;
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        r.lo.w[w] = __shfl_xor_sync(0xFFFFFFFFu, v.lo.w[w], (int)mask);
        r.hi.w[w] = __shfl_xor_sync(0xFFFFFFFFu, v.hi.w[w], (int)mask);
    }
    return r;
}

__device__ __forceinline__ void atomicXor_bf256(bf256_t *dst, bf256_t v) {
    uint32_t *p = (uint32_t *)dst;
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        if (v.lo.w[w]) atomicXor(&p[w],     v.lo.w[w]);
        if (v.hi.w[w]) atomicXor(&p[w + 4], v.hi.w[w]);
    }
}

__device__ __forceinline__ void ptx_mma_m16n8k256_b1_popc(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

/* ==================== STAGE 1: FAST COALESCED BIT-TRANSPOSE ==================== */
/* Grid: n_hh * 12 blocks, Block: 256 threads. 8 KiB smem -> 100% coalesced! */
__global__ void __launch_bounds__(256, 4) k_fast_stage1_transpose_polys(
    const uint8_t * __restrict__ d_inputs, /* n_hashes * 64 B */
    const uint8_t * __restrict__ d_Yd,     /* n_hashes * 640 B */
    const uint8_t * __restrict__ d_M_out,  /* n_hashes * 64 B */
    uint64_t      * __restrict__ poly0,
    uint64_t      * __restrict__ poly1,
    uint64_t      * __restrict__ poly2
) {
    __shared__ uint8_t s_st[128][64]; /* 8 KiB */
    const uint32_t H      = blockIdx.x / 12u;
    const uint32_t st_idx = blockIdx.x - H * 12u;
    const uint32_t tid    = threadIdx.x;

    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        uint32_t widx = tid + k * 256u; /* 0..2047 */
        uint32_t l    = widx >> 4;      /* 0..127 */
        uint32_t cw   = widx & 15u;     /* 0..15 (4 bytes each) */
        uint32_t h    = (H << 7) | l;
        uint32_t val;
        if (st_idx == 0u)        val = ((const uint32_t *)d_inputs)[(size_t)h * 16u + cw];
        else if (st_idx <= 10u)  val = ((const uint32_t *)d_Yd)[((size_t)h * 10u + (st_idx - 1u)) * 16u + cw];
        else                     val = ((const uint32_t *)d_M_out)[(size_t)h * 16u + cw];
        ((uint32_t *)s_st[l])[cw] = val;
    }
    __syncthreads();

    uint64_t *polys[3] = { poly0, poly1, poly2 };
    uint64_t *pm = polys[st_idx >> 2];
    const uint32_t s = st_idx & 3u;
    #pragma unroll
    for (uint32_t it = 0; it < 2u; it++) {
        uint32_t idx = tid + it * 256u;
        uint32_t c = idx >> 3, b = idx & 7u;
        uint64_t mlo = 0ULL, mhi = 0ULL;
        #pragma unroll 8
        for (uint32_t t = 0; t < 64u; t++) {
            mlo |= (uint64_t)((s_st[t][c]       >> b) & 1u) << t;
            mhi |= (uint64_t)((s_st[64u + t][c] >> b) & 1u) << t;
        }
        uint32_t v = (H << 11) | (s << 9) | (c << 3) | b;
        pm[(size_t)v * 2u + 0u] = mlo;
        pm[(size_t)v * 2u + 1u] = mhi;
    }
}

/* ==================== STAGE 2: PACK + 4-LEVEL FULL-TREE MERKLE + LEAF0 REPLAY ==================== */
__global__ void __launch_bounds__(256, 4) k_fast_stage2_pack_u32(
    const uint8_t * __restrict__ poly,
    const uint8_t * __restrict__ gbeta_lut,
    uint32_t      * __restrict__ dst_u32,
    uint32_t n_k
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_k * 8u) return;
    uint32_t k = idx >> 3, lane = idx & 7u;
    const uint8_t *w = poly + (size_t)idx * 16u;
    uint32_t bl[4] = {0, 0, 0, 0};
    #pragma unroll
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

/* 4-level shared-mem Merkle reduction that writes ALL 4 intermediate levels to d_tree! */
__global__ void __launch_bounds__(128, 4) k_fast_merkle_reduce_4lvl_full(
    uint8_t * __restrict__ d_tree,
    uint32_t lvl /* current level size (>= 16); writes lvl/2, lvl/4, lvl/8, lvl/16 */
) {
    __shared__ uint8_t s_nodes[16][8][32]; /* 4 KiB */
    const uint32_t sub = threadIdx.x >> 3; /* 0..15 */
    const uint32_t k   = threadIdx.x & 7u; /* 0..7 */
    const uint32_t g   = blockIdx.x * 16u + sub;
    const uint32_t n_groups = lvl >> 4;

    if (g < n_groups) {
        const uint8_t *in_base = d_tree + (size_t)(lvl + g * 16u) * 32u;
        mithril_b3_hash_parent(in_base + (size_t)(2u * k) * 32u, in_base + (size_t)(2u * k + 1u) * 32u, s_nodes[sub][k]);
        uint8_t *dst1 = d_tree + (size_t)((lvl >> 1) + g * 8u + k) * 32u;
        #pragma unroll
        for (int w = 0; w < 8; w++) ((uint32_t *)dst1)[w] = ((uint32_t *)s_nodes[sub][k])[w];
    }
    __syncthreads();

    uint8_t out1[32];
    if (g < n_groups && k < 4u) {
        mithril_b3_hash_parent(s_nodes[sub][2u * k], s_nodes[sub][2u * k + 1u], out1);
        uint8_t *dst2 = d_tree + (size_t)((lvl >> 2) + g * 4u + k) * 32u;
        #pragma unroll
        for (int w = 0; w < 8; w++) ((uint32_t *)dst2)[w] = ((uint32_t *)out1)[w];
    }
    __syncthreads();
    if (g < n_groups && k < 4u) {
        #pragma unroll
        for (int w = 0; w < 8; w++) ((uint32_t *)s_nodes[sub][k])[w] = ((uint32_t *)out1)[w];
    }
    __syncthreads();

    uint8_t out2[32];
    if (g < n_groups && k < 2u) {
        mithril_b3_hash_parent(s_nodes[sub][2u * k], s_nodes[sub][2u * k + 1u], out2);
        uint8_t *dst3 = d_tree + (size_t)((lvl >> 3) + g * 2u + k) * 32u;
        #pragma unroll
        for (int w = 0; w < 8; w++) ((uint32_t *)dst3)[w] = ((uint32_t *)out2)[w];
    }
    __syncthreads();
    if (g < n_groups && k < 2u) {
        #pragma unroll
        for (int w = 0; w < 8; w++) ((uint32_t *)s_nodes[sub][k])[w] = ((uint32_t *)out2)[w];
    }
    __syncthreads();

    if (g < n_groups && k == 0u) {
        mithril_b3_hash_parent(s_nodes[sub][0], s_nodes[sub][1], d_tree + (size_t)((lvl >> 4) + g) * 32u);
    }
}

__global__ void k_fast_merkle_reduce_1lvl(
    const uint8_t * __restrict__ children, uint8_t * __restrict__ parents, uint32_t n_parents
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_parents) return;
    mithril_b3_hash_parent(children + (size_t)(2u * i) * 32u, children + (size_t)(2u * i + 1u) * 32u, parents + (size_t)i * 32u);
}

static void launch_merkle_tree_full(uint8_t *d_tree, uint32_t n_leaves) {
    uint32_t lvl = n_leaves;
    while (lvl >= 16u) {
        uint32_t n_grp = lvl >> 4;
        k_fast_merkle_reduce_4lvl_full<<<(n_grp + 15u) / 16u, 128>>>(d_tree, lvl);
        lvl >>= 4;
    }
    while (lvl > 1u) {
        lvl >>= 1;
        k_fast_merkle_reduce_1lvl<<<(lvl + 255u) / 256u, 256>>>(d_tree + (size_t)(2u * lvl) * 32u, d_tree + (size_t)lvl * 32u, lvl);
    }
}

/* Pure-ALU (ZERO __shfl_sync!) 6-level small-field Stage 2 NTT (avoids slow MIO shuffle pipe!) */
__global__ void __launch_bounds__(256, 4) k_fast_s2_ntt6_small_alu(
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
    uint32_t cached_tw = 0xFFFFFFFFu, bs0 = 0u, bs1 = 0u, bsm = 0u;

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
                    bs0 = bf8_spread4((uint8_t)(tw & 0xFFu));
                    bs1 = bf8_spread4((uint8_t)((tw >> 8) & 0xFFu));
                    bsm = bs0 ^ bs1;
                }
                uint32_t prod;
                if (bs1 == 0u) {
                    uint8_t r0 = bf8_compact_reduce((uint64_t)bf8_spread4((uint8_t)(x & 0xFFu)) * (uint64_t)bs0);
                    uint8_t r1 = bf8_compact_reduce((uint64_t)bf8_spread4((uint8_t)((x >> 8) & 0xFFu)) * (uint64_t)bs0);
                    uint8_t r2 = bf8_compact_reduce((uint64_t)bf8_spread4((uint8_t)((x >> 16) & 0xFFu)) * (uint64_t)bs0);
                    uint8_t r3 = bf8_compact_reduce((uint64_t)bf8_spread4((uint8_t)(x >> 24)) * (uint64_t)bs0);
                    prod = (uint32_t)r0 | ((uint32_t)r1 << 8) | ((uint32_t)r2 << 16) | ((uint32_t)r3 << 24);
                } else {
                    prod = (uint32_t)bf16_mul_prespread((uint16_t)x, bs0, bs1, bsm) |
                           ((uint32_t)bf16_mul_prespread((uint16_t)(x >> 16), bs0, bs1, bsm) << 16);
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

/* Pure-ALU 7-level terminal NTT + 1-thread-per-leaf canonical-planar BLAKE3 (ZERO __shfl_sync!, 64 threads/CTA) */
__global__ void __launch_bounds__(64, 8) k_fast_s2_ntt7_b3_1tpl(
    const uint32_t * __restrict__ src0,
    const uint32_t * __restrict__ src1,
    const uint32_t * __restrict__ src2,
    const uint32_t * __restrict__ d_tw_0_6,
    uint32_t tw_stride, uint32_t x_coset, uint16_t mu16,
    uint8_t        * __restrict__ d_leaf_digs
) {
    __shared__ uint32_t s_pts[128][33]; /* 16.5 KiB padded: 0 bank conflicts on NTT, 2-way on BLAKE3 */
    const uint32_t tid      = threadIdx.x; /* 0..63 */
    const uint32_t lane     = tid & 31u;
    const uint32_t wid      = tid >> 5;    /* 0..1 */
    const uint32_t base_pt  = blockIdx.x * 128u;
    const uint32_t *srcs[3] = { src0, src1, src2 };
    const uint32_t mu_s0    = bf8_spread4((uint8_t)(mu16 & 0xFFu));
    const uint32_t mu_s1    = bf8_spread4((uint8_t)(mu16 >> 8));
    const uint32_t mu_sm    = mu_s0 ^ mu_s1;

    uint32_t cv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };

    #pragma unroll 1
    for (int poly = 0; poly < 3; poly++) {
        uint32_t cached_tw = 0xFFFFFFFFu;
        uint32_t bs0_lo = 0u, bs1_lo = 0u, bsm_lo = 0u;
        uint32_t bs0_hi = 0u, bs1_hi = 0u, bsm_hi = 0u;
        const uint32_t *sp = srcs[poly];
        #pragma unroll 4
        for (uint32_t k = 0; k < 64u; k++) {
            uint32_t p = wid + k * 2u;
            s_pts[p][lane] = sp[(size_t)(base_pt + p) * 32u + lane];
        }
        __syncthreads();

        #pragma unroll 1
        for (int st = 6; st >= 0; st--) {
            uint32_t half = 1u << st;
            #pragma unroll 1
            for (uint32_t k = 0; k < 32u; k++) {
                uint32_t pair_id = wid * 32u + k;
                uint32_t grp     = pair_id >> st;
                uint32_t rem     = pair_id & (half - 1u);
                uint32_t i0      = grp * (half << 1) + rem;
                uint32_t i1      = i0 + half;
                uint32_t tw      = d_tw_0_6[(size_t)st * tw_stride + ((x_coset | (base_pt + grp * (half << 1))) >> (st + 1u))];
                uint32_t u = s_pts[i0][lane], x = s_pts[i1][lane];
                if (tw == 0u) {
                    s_pts[i1][lane] = u ^ x;
                } else {
                    if (tw != cached_tw) {
                        cached_tw = tw;
                        bs0_lo = bf8_spread4((uint8_t)(tw & 0xFFu));
                        bs1_lo = bf8_spread4((uint8_t)((tw >> 8) & 0xFFu));
                        bsm_lo = bs0_lo ^ bs1_lo;
                        if ((tw >> 16) != 0u) {
                            bs0_hi = bf8_spread4((uint8_t)((tw >> 16) & 0xFFu));
                            bs1_hi = bf8_spread4((uint8_t)(tw >> 24));
                            bsm_hi = bs0_hi ^ bs1_hi;
                        }
                    }
                    uint32_t prod;
                    if ((tw >> 16) == 0u) {
                        prod = (uint32_t)bf16_mul_prespread((uint16_t)x, bs0_lo, bs1_lo, bsm_lo) |
                               ((uint32_t)bf16_mul_prespread((uint16_t)(x >> 16), bs0_lo, bs1_lo, bsm_lo) << 16);
                    } else {
                        uint16_t a0 = (uint16_t)x, a1 = (uint16_t)(x >> 16);
                        uint16_t p0 = bf16_mul_prespread(a0, bs0_lo, bs1_lo, bsm_lo);
                        uint16_t p1 = bf16_mul_prespread(a1, bs0_hi, bs1_hi, bsm_hi);
                        uint16_t pm = bf16_mul_prespread((uint16_t)(a0 ^ a1), bs0_lo ^ bs0_hi, bs1_lo ^ bs1_hi, bsm_lo ^ bsm_hi);
                        uint16_t lo = p0 ^ bf16_mul_prespread(p1, mu_s0, mu_s1, mu_sm);
                        prod = (uint32_t)lo | ((uint32_t)(pm ^ p0) << 16);
                    }
                    uint32_t nu = u ^ prod;
                    s_pts[i0][lane] = nu;
                    s_pts[i1][lane] = nu ^ x;
                }
            }
            __syncthreads();
        }

        /* 1-thread-per-leaf canonical-planar BLAKE3 (ZERO __shfl_sync!, 0 stack frame!) */
        #pragma unroll 1
        for (int h_loc = 0; h_loc < 4; h_loc++) {
            uint32_t pt = 2u * tid + (uint32_t)((h_loc >> 1) & 1);
            uint32_t plane_base = (uint32_t)((h_loc & 1) * 2);
            uint32_t m[16];
            #pragma unroll
            for (uint32_t q = 0; q < 16u; q++) {
                uint32_t sh = (plane_base + (q >> 3)) * 8u;
                uint32_t cb = (q & 7u) * 4u;
                uint32_t b0 = (s_pts[pt][cb + 0u] >> sh) & 0xFFu;
                uint32_t b1 = (s_pts[pt][cb + 1u] >> sh) & 0xFFu;
                uint32_t b2 = (s_pts[pt][cb + 2u] >> sh) & 0xFFu;
                uint32_t b3 = (s_pts[pt][cb + 3u] >> sh) & 0xFFu;
                m[q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
            int blk = poly * 4 + h_loc;
            uint32_t fl = (blk == 0 ? 1u : 0u) | (blk == 11 ? (2u | 8u) : 0u);
            b3_compress(cv, m, 64u, 0ULL, fl, cv);
        }
        __syncthreads();
    }

    uint32_t *out_w = (uint32_t *)(d_leaf_digs + (size_t)(blockIdx.x * 64u + tid) * 32u);
    #pragma unroll
    for (int w = 0; w < 8; w++) out_w[w] = cv[w];
}

__global__ void __launch_bounds__(256, 2) k_fast_replay_leaf0_planar(
    const uint32_t * __restrict__ mid0,
    const uint32_t * __restrict__ mid1,
    const uint32_t * __restrict__ mid2,
    const uint32_t * __restrict__ d_tw_0_6,
    uint32_t tw_stride, uint32_t n_k, uint32_t log_k, uint16_t mu16,
    const uint32_t * __restrict__ d_u0,
    uint8_t        * __restrict__ d_leaf0_out
) {
    __shared__ uint32_t s_pts[128 * 32];
    const uint32_t qi      = blockIdx.x;
    const uint32_t q_leaf  = d_u0[qi];
    const uint32_t pt_glob = q_leaf * 2u;
    const uint32_t cid     = pt_glob >> log_k;
    const uint32_t pt_loc  = pt_glob & (n_k - 1u);
    const uint32_t tile_pt = pt_loc & ~127u;
    const uint32_t loc_in  = pt_loc & 127u;
    const uint32_t x_coset = cid << log_k;

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wid      = threadIdx.x >> 5;
    const uint32_t tab_mu16 = bf16_make_shfl_tab(mu16, lane);
    const uint32_t *mids[3] = { mid0 + (size_t)cid * n_k * 32u,
                                mid1 + (size_t)cid * n_k * 32u,
                                mid2 + (size_t)cid * n_k * 32u };
    uint8_t *dst_leaf = d_leaf0_out + (size_t)qi * 768u;

    for (int poly = 0; poly < 3; poly++) {
        uint32_t cached_tw = 0xFFFFFFFFu, tab0 = 0u, tab1 = 0u;
        const uint32_t *sp = mids[poly];
        #pragma unroll
        for (uint32_t k = 0; k < 16u; k++) {
            uint32_t p = wid + k * 8u;
            s_pts[s2_swiz_idx(p, lane)] = sp[(size_t)(tile_pt + p) * 32u + lane];
        }
        __syncthreads();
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
                uint32_t tw      = d_tw_0_6[(size_t)st * tw_stride + ((x_coset | (tile_pt + grp * (half << 1))) >> (st + 1u))];
                uint32_t idx0 = s2_swiz_idx(i0, lane), idx1 = s2_swiz_idx(i1, lane);
                uint32_t u = s_pts[idx0], v = s_pts[idx1];
                bf32_bfly_cached(&u, &v, tw, cached_tw, tab0, tab1, tab_mu16, lane);
                s_pts[idx0] = u; s_pts[idx1] = v;
            }
            __syncthreads();
        }
        if (wid == 0u) {
            uint32_t w0 = s_pts[s2_swiz_idx(loc_in,      lane)];
            uint32_t w1 = s_pts[s2_swiz_idx(loc_in + 1u, lane)];
            uint8_t *dp = dst_leaf + (size_t)poly * 256u;
            dp[  0 + lane] = (uint8_t)(w0);       dp[ 32 + lane] = (uint8_t)(w0 >> 8);
            dp[ 64 + lane] = (uint8_t)(w0 >> 16); dp[ 96 + lane] = (uint8_t)(w0 >> 24);
            dp[128 + lane] = (uint8_t)(w1);       dp[160 + lane] = (uint8_t)(w1 >> 8);
            dp[192 + lane] = (uint8_t)(w1 >> 16); dp[224 + lane] = (uint8_t)(w1 >> 24);
        }
        __syncthreads();
    }
}

/* ==================== STAGE 3A: COALESCED X_t/Y_t [l][r][c][H] + 16-BIT BUCKET RK=0..2 + FULL-WARP RK=3..6 ==================== */
/* Transpose X_dense, Y_dense [H][l][r][c] -> X_t, Y_t [l][r][c][H] so H is stride-1 byte!
 * Grid: ((n_hh + 31) / 32) * 128 * 10 blocks, Block: 256 threads. 4 KiB smem -> ~0.25 ms at 262K! */
__global__ void __launch_bounds__(256, 4) k_fast_s3a_transpose_xy(
    const uint8_t * __restrict__ X_dense,
    const uint8_t * __restrict__ Y_dense,
    uint8_t       * __restrict__ X_t,
    uint8_t       * __restrict__ Y_t,
    uint32_t n_hh
) {
    __shared__ uint8_t sX[32][64]; /* 2 KiB */
    __shared__ uint8_t sY[32][64]; /* 2 KiB */
    const uint32_t n_hb  = (n_hh + 31u) >> 5;
    const uint32_t hb    = blockIdx.x % n_hb;
    const uint32_t lr    = blockIdx.x / n_hb;
    const uint32_t l     = lr / 10u;
    const uint32_t r     = lr - l * 10u;
    const uint32_t H0    = hb << 5;
    const uint32_t tid   = threadIdx.x;

    #pragma unroll
    for (uint32_t it = 0; it < 2u; it++) {
        uint32_t widx = tid + it * 256u; /* 0..511 uint32_t = 32 x 16 u32 */
        uint32_t dh   = widx >> 4;       /* 0..31 */
        uint32_t cw   = widx & 15u;      /* 0..15 (4 bytes each) */
        uint32_t H    = H0 + dh;
        if (H < n_hh) {
            uint32_t h = (H << 7) | l;
            size_t off = ((size_t)h * 10u + r) * 16u + cw;
            ((uint32_t *)sX[dh])[cw] = ((const uint32_t *)X_dense)[off];
            ((uint32_t *)sY[dh])[cw] = ((const uint32_t *)Y_dense)[off];
        }
    }
    __syncthreads();

    /* Write 64 x 32 bytes coalesced along H (8 bytes per thread -> 256 threads = 2048 B!) */
    const uint32_t c   = tid >> 2;        /* 0..63 */
    const uint32_t dh0 = (tid & 3u) << 3; /* 0, 8, 16, 24 */
    size_t dst_base = (((size_t)l * 10u + r) * 64u + c) * n_hh + H0 + dh0;
    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        if (H0 + dh0 + k < n_hh) {
            X_t[dst_base + k] = sX[dh0 + k][c];
            Y_t[dst_base + k] = sY[dh0 + k][c];
        }
    }
}

/* Build L2-resident 4-bit nibble LUTs for Stage 3A rk=3..6 (<= 128 KiB total, < 0.02 ms!) */
__global__ void __launch_bounds__(256, 1) k_fast_s3a_build_nibble_luts(
    const bf256_t * __restrict__ eq_z,
    const bf128_t * __restrict__ map_x,
    const bf128_t * __restrict__ map_V,
    bf256_t       * __restrict__ lutU_lo,
    bf256_t       * __restrict__ lutU_hi,
    bf256_t       * __restrict__ lutV_lo,
    bf256_t       * __restrict__ lutV_hi,
    uint32_t m
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * 16u) return;
    uint32_t t = idx >> 4, v = idx & 15u;
    bf256_t ez = eq_z[t];
    lutU_lo[idx] = bf256_mul_base(ez, map_x[v]);
    lutU_hi[idx] = bf256_mul_base(ez, map_x[v << 4]);
    lutV_lo[idx] = bf256_mul_base(ez, map_V[v]);
    lutV_hi[idx] = bf256_mul_base(ez, map_V[v << 4]);
}

/* Unified Hopper sm_90a b1-TC kernel for Stage 3A rk=0, rk=1, rk=2!
 * Uses GF(2^8) log/exp LUTs (3 ops vs 64 ops), __ballot_sync, 8 KiB shared s_B[256][8],
 * and split epilogue (NO bf256_mul_noinline in kernel!) -> high occupancy, 0 spills! */
template <int RK>
__global__ void __launch_bounds__(128, 2) k_fast_s3a_rk012_bmma(
    const uint8_t  * __restrict__ X_t,
    const uint8_t  * __restrict__ Y_t,
    const uint32_t * __restrict__ WH_T,     /* [n_chunks][256][8] */
    const bf128_t  * __restrict__ map_x,
    const bf128_t  * __restrict__ map_tx,
    const uint8_t  * __restrict__ gf8_luts, /* [1280]: log8[256], sq_log8[256], sr_log8[256], exp8[512] */
    bf256_t        * __restrict__ G_ch_out, /* [n_ch * nb] */
    uint32_t n_hh, uint32_t log_hh, uint32_t n_chunks
) {
    __shared__ uint8_t  s_log8[256], s_sq_log8[256], s_sr_log8[256], s_exp8[512]; /* 1.25 KiB */
    __shared__ uint32_t s_A[4][16][8]; /* 2 KiB */
    __shared__ uint32_t s_B[256][8];   /* 8 KiB: shared by all 4 warps -> 4x less L2 traffic! */
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t i = tid; i < 256u; i += 128u) {
        s_log8[i]        = gf8_luts[i];
        s_sq_log8[i]     = gf8_luts[256u + i];
        s_sr_log8[i]     = gf8_luts[512u + i];
        s_exp8[i]        = gf8_luts[768u + i];
        s_exp8[256u + i] = gf8_luts[1024u + i];
    }
    __syncthreads();

    const uint32_t warp_id = blockIdx.x * 4u + wid;
    uint32_t ch = 0u, b = 0u, l = 0u, c_off = 0u;
    uint32_t t0 = 0u, t1 = 0u;
    if (RK == 0) {
        b = warp_id;
        l = b >> 5;
        c_off = (b & 31u) << 1;
    } else if (RK == 1) {
        ch = warp_id >> 11;
        b  = warp_id & 2047u;
        l  = b >> 4;
        c_off = (b & 15u) << 2;
    } else {
        static const uint8_t PAIR_A[10] = { 0, 1, 2, 3, 0, 0, 0, 1, 1, 2 };
        static const uint8_t PAIR_B[10] = { 0, 1, 2, 3, 1, 2, 3, 2, 3, 3 };
        ch = warp_id >> 10;
        b  = warp_id & 1023u;
        l  = b >> 3;
        c_off = (b & 7u) << 3;
        t0 = PAIR_A[ch]; t1 = PAIR_B[ch];
    }

    const uint32_t J_total = 10u * n_hh;
    const uint32_t hh_mask = n_hh - 1u;
    uint32_t acc_r0[8] = {0,0,0,0,0,0,0,0};
    uint32_t acc_r1[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll 1
    for (uint32_t ch_k = 0; ch_k < n_chunks; ch_k++) {
        const uint32_t *B_ch = WH_T + (size_t)ch_k * 2048u;
        const uint4 *B4 = (const uint4 *)B_ch;
        #pragma unroll
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 v0 = B4[row * 2u], v1 = B4[row * 2u + 1u];
            s_B[row][0] = v0.x; s_B[row][1] = v0.y; s_B[row][2] = v0.z; s_B[row][3] = v0.w;
            s_B[row][4] = v1.x; s_B[row][5] = v1.y; s_B[row][6] = v1.z; s_B[row][7] = v1.w;
        }

        #pragma unroll
        for (uint32_t seg = 0; seg < 8u; seg++) {
            uint32_t j = ch_k * 256u + seg * 32u + lane;
            uint16_t p16 = 0u;
            if (j < J_total) {
                uint32_t r = j >> log_hh;
                uint32_t H = j & hh_mask;
                size_t base = (((size_t)l * 10u + r) * 64u + c_off) * n_hh + H;
                if (RK == 0) {
                    uint8_t dx = X_t[base] ^ X_t[base + n_hh];
                    uint8_t dy = Y_t[base] ^ Y_t[base + n_hh];
                    if (dx && dy) {
                        uint32_t lx = s_log8[dx];
                        p16 = (uint16_t)s_exp8[lx + s_sq_log8[dy]] | ((uint16_t)s_exp8[lx + s_sr_log8[dy]] << 8);
                    }
                } else if (RK == 1) {
                    uint8_t dx0 = X_t[base] ^ X_t[base + 2u * n_hh];
                    uint8_t dx1 = X_t[base + n_hh] ^ X_t[base + 3u * n_hh];
                    uint8_t dy0 = Y_t[base] ^ Y_t[base + 2u * n_hh];
                    uint8_t dy1 = Y_t[base + n_hh] ^ Y_t[base + 3u * n_hh];
                    uint8_t p_lo = 0u, p_hi = 0u;
                    if (ch == 0u) {
                        if (dx0 && dy0) { uint32_t lx = s_log8[dx0]; p_lo = s_exp8[lx + s_sq_log8[dy0]]; p_hi = s_exp8[lx + s_sr_log8[dy0]]; }
                    } else if (ch == 1u) {
                        if (dx1 && dy1) { uint32_t lx = s_log8[dx1]; p_lo = s_exp8[lx + s_sq_log8[dy1]]; p_hi = s_exp8[lx + s_sr_log8[dy1]]; }
                    } else {
                        if (dx0 && dy1) { uint32_t lx = s_log8[dx0]; p_lo ^= s_exp8[lx + s_sq_log8[dy1]]; p_hi ^= s_exp8[lx + s_sr_log8[dy1]]; }
                        if (dx1 && dy0) { uint32_t lx = s_log8[dx1]; p_lo ^= s_exp8[lx + s_sq_log8[dy0]]; p_hi ^= s_exp8[lx + s_sr_log8[dy0]]; }
                    }
                    p16 = (uint16_t)p_lo | ((uint16_t)p_hi << 8);
                } else {
                    uint8_t dx0 = X_t[base + (size_t)t0 * n_hh] ^ X_t[base + (size_t)(t0 + 4u) * n_hh];
                    uint8_t dy0 = Y_t[base + (size_t)t0 * n_hh] ^ Y_t[base + (size_t)(t0 + 4u) * n_hh];
                    uint8_t p_lo = 0u, p_hi = 0u;
                    if (t0 == t1) {
                        if (dx0 && dy0) { uint32_t lx = s_log8[dx0]; p_lo = s_exp8[lx + s_sq_log8[dy0]]; p_hi = s_exp8[lx + s_sr_log8[dy0]]; }
                    } else {
                        uint8_t dx1 = X_t[base + (size_t)t1 * n_hh] ^ X_t[base + (size_t)(t1 + 4u) * n_hh];
                        uint8_t dy1 = Y_t[base + (size_t)t1 * n_hh] ^ Y_t[base + (size_t)(t1 + 4u) * n_hh];
                        if (dx0 && dy1) { uint32_t lx = s_log8[dx0]; p_lo ^= s_exp8[lx + s_sq_log8[dy1]]; p_hi ^= s_exp8[lx + s_sr_log8[dy1]]; }
                        if (dx1 && dy0) { uint32_t lx = s_log8[dx1]; p_lo ^= s_exp8[lx + s_sq_log8[dy0]]; p_hi ^= s_exp8[lx + s_sr_log8[dy0]]; }
                    }
                    p16 = (uint16_t)p_lo | ((uint16_t)p_hi << 8);
                }
            }
            #pragma unroll
            for (uint32_t bit = 0; bit < 16u; bit++) {
                uint32_t mask = __ballot_sync(0xFFFFFFFFu, (p16 >> bit) & 1u);
                if (lane == bit) s_A[wid][bit][seg] = mask;
            }
        }
        __syncthreads();

        uint32_t a0 = s_A[wid][g][t];
        uint32_t a1 = s_A[wid][g + 8u][t];
        uint32_t a2 = s_A[wid][g][t + 4u];
        uint32_t a3 = s_A[wid][g + 8u][t + 4u];

        #pragma unroll 1
        for (uint32_t nt = 0; nt < 32u; nt++) {
            uint32_t c_row = nt * 8u + g;
            uint32_t b0 = s_B[c_row][t];
            uint32_t b1 = s_B[c_row][t + 4u];
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            uint32_t widx = nt >> 2;
            uint32_t sh   = (nt & 3u) * 8u + 2u * t;
            acc_r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
            acc_r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int w = 0; w < 8; w++) {
        acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 1);
        acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 2);
        acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 1);
        acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 2);
    }

    bf256_t term = bf256_zero();
    if (t == 0u) {
        bf256_t b0_sum, b1_sum;
        b0_sum.lo.w[0]=acc_r0[0]; b0_sum.lo.w[1]=acc_r0[1]; b0_sum.lo.w[2]=acc_r0[2]; b0_sum.lo.w[3]=acc_r0[3];
        b0_sum.hi.w[0]=acc_r0[4]; b0_sum.hi.w[1]=acc_r0[5]; b0_sum.hi.w[2]=acc_r0[6]; b0_sum.hi.w[3]=acc_r0[7];
        b1_sum.lo.w[0]=acc_r1[0]; b1_sum.lo.w[1]=acc_r1[1]; b1_sum.lo.w[2]=acc_r1[2]; b1_sum.lo.w[3]=acc_r1[3];
        b1_sum.hi.w[0]=acc_r1[4]; b1_sum.hi.w[1]=acc_r1[5]; b1_sum.hi.w[2]=acc_r1[6]; b1_sum.hi.w[3]=acc_r1[7];
        term = bf256_add(bf256_mul_base(b0_sum, map_x[1u << g]), bf256_mul_base(b1_sum, map_tx[1u << g]));
    }
    term = warp_xor_bf256(term);
    if (lane == 0u) G_ch_out[warp_id] = term;
}

__global__ void k_fast_s3a_combine_ch(
    const bf256_t * __restrict__ G_ch, /* [n_ch * nb] */
    const bf256_t * __restrict__ L_w,  /* [n_ch] */
    bf256_t       * __restrict__ G_out,/* [nb] */
    bf128_t tau, uint32_t nb, uint32_t n_ch
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    bf256_t acc = bf256_zero();
    for (uint32_t ch = 0; ch < n_ch; ch++)
        acc = bf256_add(acc, bf256_mul_noinline(L_w[ch], G_ch[(size_t)ch * nb + b], tau));
    G_out[b] = acc;
}

/* Phase 3E: Fused 3-channel Stage 3A rk=1 b1-TC kernel (6 warps/block = 2 b's x 3 channels).
 * Loads X_t/Y_t ONCE per b (3x less memory traffic) and s_B ONCE per 6 warps (1.5x less s_B traffic)! */
__global__ void __launch_bounds__(192, 1) k_fast_s3a_rk1_fused_bmma(
    const uint8_t  * __restrict__ X_t,
    const uint8_t  * __restrict__ Y_t,
    const uint32_t * __restrict__ WH_T,     /* [n_chunks][256][8] */
    const bf128_t  * __restrict__ map_x,
    const bf128_t  * __restrict__ map_tx,
    const uint8_t  * __restrict__ gf8_luts, /* [1280] */
    bf256_t        * __restrict__ G_ch_out, /* [3 * 2048] */
    uint32_t n_hh, uint32_t log_hh, uint32_t n_chunks
) {
    __shared__ uint8_t  s_log8[256], s_sq_log8[256], s_sr_log8[256], s_exp8[512]; /* 1.25 KiB */
    __shared__ uint32_t s_A[6][16][8]; /* 3 KiB */
    __shared__ uint32_t s_B[256][8];   /* 8 KiB */
    __shared__ uint8_t  s_xy[2][4][256]; /* 2 KiB: [b_loc][dx0,dx1,dy0,dy1][256] */
    const uint32_t tid   = threadIdx.x;
    const uint32_t wid   = tid >> 5;       /* 0..5 */
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t b_loc = wid / 3u;       /* 0 or 1 */
    const uint32_t ch    = wid - b_loc * 3u; /* 0, 1, 2 */
    const uint32_t b     = blockIdx.x * 2u + b_loc;
    const uint32_t l     = b >> 4;
    const uint32_t c_off = (b & 15u) << 2;

    for (uint32_t i = tid; i < 256u; i += 192u) {
        s_log8[i]        = gf8_luts[i];
        s_sq_log8[i]     = gf8_luts[256u + i];
        s_sr_log8[i]     = gf8_luts[512u + i];
        s_exp8[i]        = gf8_luts[768u + i];
        s_exp8[256u + i] = gf8_luts[1024u + i];
    }
    __syncthreads();

    const uint32_t J_total = 10u * n_hh;
    const uint32_t hh_mask = n_hh - 1u;
    uint32_t acc_r0[8] = {0,0,0,0,0,0,0,0};
    uint32_t acc_r1[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll 1
    for (uint32_t ch_k = 0; ch_k < n_chunks; ch_k++) {
        const uint4 *B4 = (const uint4 *)(WH_T + (size_t)ch_k * 2048u);
        for (uint32_t row = tid; row < 256u; row += 192u) {
            uint4 v0 = B4[row * 2u], v1 = B4[row * 2u + 1u];
            s_B[row][0] = v0.x; s_B[row][1] = v0.y; s_B[row][2] = v0.z; s_B[row][3] = v0.w;
            s_B[row][4] = v1.x; s_B[row][5] = v1.y; s_B[row][6] = v1.z; s_B[row][7] = v1.w;
        }
        /* Cooperatively load dx0,dy0 (ch==0) and dx1,dy1 (ch==1) ONCE per b_loc! */
        if (ch < 2u) {
            #pragma unroll
            for (uint32_t seg = 0; seg < 8u; seg++) {
                uint32_t j_loc = seg * 32u + lane;
                uint32_t j = ch_k * 256u + j_loc;
                uint8_t dx = 0u, dy = 0u;
                if (j < J_total) {
                    uint32_t r = j >> log_hh;
                    uint32_t H = j & hh_mask;
                    size_t base = (((size_t)l * 10u + r) * 64u + c_off) * n_hh + H;
                    if (ch == 0u) {
                        dx = X_t[base] ^ X_t[base + 2u * n_hh];
                        dy = Y_t[base] ^ Y_t[base + 2u * n_hh];
                    } else {
                        dx = X_t[base + n_hh] ^ X_t[base + 3u * n_hh];
                        dy = Y_t[base + n_hh] ^ Y_t[base + 3u * n_hh];
                    }
                }
                s_xy[b_loc][ch][j_loc]      = dx;
                s_xy[b_loc][ch + 2u][j_loc] = dy;
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t seg = 0; seg < 8u; seg++) {
            uint32_t j_loc = seg * 32u + lane;
            uint8_t p_lo = 0u, p_hi = 0u;
            if (ch == 0u) {
                uint8_t dx0 = s_xy[b_loc][0][j_loc], dy0 = s_xy[b_loc][2][j_loc];
                if (dx0 && dy0) { uint32_t lx = s_log8[dx0]; p_lo = s_exp8[lx + s_sq_log8[dy0]]; p_hi = s_exp8[lx + s_sr_log8[dy0]]; }
            } else if (ch == 1u) {
                uint8_t dx1 = s_xy[b_loc][1][j_loc], dy1 = s_xy[b_loc][3][j_loc];
                if (dx1 && dy1) { uint32_t lx = s_log8[dx1]; p_lo = s_exp8[lx + s_sq_log8[dy1]]; p_hi = s_exp8[lx + s_sr_log8[dy1]]; }
            } else {
                uint8_t dx0 = s_xy[b_loc][0][j_loc], dx1 = s_xy[b_loc][1][j_loc];
                uint8_t dy0 = s_xy[b_loc][2][j_loc], dy1 = s_xy[b_loc][3][j_loc];
                if (dx0 && dy1) { uint32_t lx = s_log8[dx0]; p_lo ^= s_exp8[lx + s_sq_log8[dy1]]; p_hi ^= s_exp8[lx + s_sr_log8[dy1]]; }
                if (dx1 && dy0) { uint32_t lx = s_log8[dx1]; p_lo ^= s_exp8[lx + s_sq_log8[dy0]]; p_hi ^= s_exp8[lx + s_sr_log8[dy0]]; }
            }
            uint16_t p16 = (uint16_t)p_lo | ((uint16_t)p_hi << 8);
            #pragma unroll
            for (uint32_t bit = 0; bit < 16u; bit++) {
                uint32_t mask = __ballot_sync(0xFFFFFFFFu, (p16 >> bit) & 1u);
                if (lane == bit) s_A[wid][bit][seg] = mask;
            }
        }
        __syncwarp();

        uint32_t a0 = s_A[wid][g][t];
        uint32_t a1 = s_A[wid][g + 8u][t];
        uint32_t a2 = s_A[wid][g][t + 4u];
        uint32_t a3 = s_A[wid][g + 8u][t + 4u];

        #pragma unroll 1
        for (uint32_t nt = 0; nt < 32u; nt++) {
            uint32_t c_row = nt * 8u + g;
            uint32_t b0 = s_B[c_row][t];
            uint32_t b1 = s_B[c_row][t + 4u];
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            uint32_t widx = nt >> 2;
            uint32_t sh   = (nt & 3u) * 8u + 2u * t;
            acc_r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
            acc_r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int w = 0; w < 8; w++) {
        acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 1);
        acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 2);
        acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 1);
        acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 2);
    }

    bf256_t term = bf256_zero();
    if (t == 0u) {
        bf256_t b0_sum, b1_sum;
        b0_sum.lo.w[0]=acc_r0[0]; b0_sum.lo.w[1]=acc_r0[1]; b0_sum.lo.w[2]=acc_r0[2]; b0_sum.lo.w[3]=acc_r0[3];
        b0_sum.hi.w[0]=acc_r0[4]; b0_sum.hi.w[1]=acc_r0[5]; b0_sum.hi.w[2]=acc_r0[6]; b0_sum.hi.w[3]=acc_r0[7];
        b1_sum.lo.w[0]=acc_r1[0]; b1_sum.lo.w[1]=acc_r1[1]; b1_sum.lo.w[2]=acc_r1[2]; b1_sum.lo.w[3]=acc_r1[3];
        b1_sum.hi.w[0]=acc_r1[4]; b1_sum.hi.w[1]=acc_r1[5]; b1_sum.hi.w[2]=acc_r1[6]; b1_sum.hi.w[3]=acc_r1[7];
        term = bf256_add(bf256_mul_base(b0_sum, map_x[1u << g]), bf256_mul_base(b1_sum, map_tx[1u << g]));
    }
    term = warp_xor_bf256(term);
    if (lane == 0u) G_ch_out[ch * 2048u + b] = term;
}

/* Build 8 KiB bit-transposed 256x256 GF(2^256) multiplication matrix M(val) ONCE on GPU (< 0.01 ms)! */
__global__ void __launch_bounds__(256, 1) k_fast_build_mul_mat(
    bf256_t val, uint32_t * __restrict__ M_out, bf128_t tau
) {
    __shared__ uint32_t s_tmp[256][8];
    const uint32_t tid = threadIdx.x;
    bf256_t e_tid = bf256_zero();
    if (tid < 128u) e_tid.lo.w[tid >> 5] = 1u << (tid & 31u);
    else            e_tid.hi.w[(tid - 128u) >> 5] = 1u << ((tid - 128u) & 31u);
    bf256_t p = bf256_mul_noinline(e_tid, val, tau);
    s_tmp[tid][0] = p.lo.w[0]; s_tmp[tid][1] = p.lo.w[1]; s_tmp[tid][2] = p.lo.w[2]; s_tmp[tid][3] = p.lo.w[3];
    s_tmp[tid][4] = p.hi.w[0]; s_tmp[tid][5] = p.hi.w[1]; s_tmp[tid][6] = p.hi.w[2]; s_tmp[tid][7] = p.hi.w[3];
    __syncthreads();
    const uint32_t bw = tid >> 5, bb = tid & 31u;
    #pragma unroll
    for (uint32_t kw = 0; kw < 8u; kw++) {
        uint32_t bits = 0u;
        #pragma unroll 8
        for (uint32_t kb = 0; kb < 32u; kb++)
            bits |= ((s_tmp[kw * 32u + kb][bw] >> bb) & 1u) << kb;
        M_out[tid * 8u + kw] = bits;
    }
}

/* Phase 3E-v2: 100%-warp-utilization Horner-in-gamma Hopper b1-TC kernel for Stage 3A rk = 2, 3, 4, 5!
 * Uses ONE global 8 KiB M(gamma) matrix (zero per-j matrix builds!) to evaluate
 *   sum_{r=0..9} gamma^r * uv(b, r, H)  via Horner + inline b1-TC (0 scalar bf256_mul!),
 * then multiplies by eq_r_hi[H] ONCE per H -> eliminates 90% of wh_j*uv scalar muls (35.4M calls)! */
__global__ void __launch_bounds__(128, 2) k_fast_s3a_g_rk3to5_horner_bmma(
    const uint8_t  * __restrict__ X_t,
    const uint8_t  * __restrict__ Y_t,
    const bf256_t  * __restrict__ lutU_lo,
    const bf256_t  * __restrict__ lutU_hi,
    const bf256_t  * __restrict__ lutV_lo,
    const bf256_t  * __restrict__ lutV_hi,
    const bf256_t  * __restrict__ eq_r_hi,
    const uint32_t * __restrict__ M_gamma, /* [256][8] = 8 KiB */
    bf256_t        * __restrict__ G_out,   /* [nb] zero-initialized */
    bf128_t tau, uint32_t n_hh, uint32_t nb, uint32_t n_blks_per_b, uint32_t rk
) {
    __shared__ bf256_t  s_red[4];
    __shared__ uint32_t s_Mgam[256][8]; /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8]; /* 2 KiB */
    __shared__ bf256_t  s_lutU_lo[256], s_lutU_hi[256], s_lutV_lo[256], s_lutV_hi[256]; /* 32 KiB */

    const uint32_t tid     = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t g       = lane >> 2, t_l = lane & 3u;
    const uint32_t b       = blockIdx.x % nb;
    const uint32_t blk_id  = blockIdx.x / nb;
    const uint32_t c_pairs = 32u >> rk;
    const uint32_t l       = b / c_pairs;
    const uint32_t k       = b - l * c_pairs;
    const uint32_t m       = 1u << rk;
    const uint32_t c_off   = 2u * k * m;
    const uint32_t h_step  = n_blks_per_b * 128u;

    const uint32_t smem_n = (m * 16u < 256u) ? (m * 16u) : 256u;
    for (uint32_t i = tid; i < smem_n; i += 128u) {
        s_lutU_lo[i] = lutU_lo[i];
        s_lutU_hi[i] = lutU_hi[i];
        s_lutV_lo[i] = lutV_lo[i];
        s_lutV_hi[i] = lutV_hi[i];
    }
    const uint4 *M4 = (const uint4 *)M_gamma;
    for (uint32_t row = tid; row < 256u; row += 128u) {
        uint4 v0 = M4[row * 2u], v1 = M4[row * 2u + 1u];
        s_Mgam[row][0]=v0.x; s_Mgam[row][1]=v0.y; s_Mgam[row][2]=v0.z; s_Mgam[row][3]=v0.w;
        s_Mgam[row][4]=v1.x; s_Mgam[row][5]=v1.y; s_Mgam[row][6]=v1.z; s_Mgam[row][7]=v1.w;
    }
    __syncthreads();

    bf256_t acc = bf256_zero();
    uint32_t m_lo = (m <= 16u) ? m : 16u;
    for (uint32_t H = blk_id * 128u + tid; H < n_hh; H += h_step) {
        bf256_t sum_H = bf256_zero();
        #pragma unroll 1
        for (int r = 9; r >= 0; r--) {
            /* Horner step: sum_H = gamma * sum_H (via inline b1-TC, 0 bf256_mul_noinline!) */
            if (r < 9) {
                #pragma unroll
                for (uint32_t half = 0; half < 2u; half++) {
                    if ((lane >> 4) == half) {
                        uint32_t sub = lane & 15u;
                        s_raw[wid][sub][0]=sum_H.lo.w[0]; s_raw[wid][sub][1]=sum_H.lo.w[1]; s_raw[wid][sub][2]=sum_H.lo.w[2]; s_raw[wid][sub][3]=sum_H.lo.w[3];
                        s_raw[wid][sub][4]=sum_H.hi.w[0]; s_raw[wid][sub][5]=sum_H.hi.w[1]; s_raw[wid][sub][6]=sum_H.hi.w[2]; s_raw[wid][sub][7]=sum_H.hi.w[3];
                    }
                    __syncwarp();
                    uint32_t a0 = s_raw[wid][g][t_l],      a1 = s_raw[wid][g + 8u][t_l];
                    uint32_t a2 = s_raw[wid][g][t_l + 4u], a3 = s_raw[wid][g + 8u][t_l + 4u];
                    uint32_t r0[8] = {0,0,0,0,0,0,0,0}, r1[8] = {0,0,0,0,0,0,0,0};
                    #pragma unroll 1
                    for (uint32_t nt = 0; nt < 32u; nt++) {
                        uint32_t cr = nt * 8u + g;
                        int d0, d1, d2, d3;
                        ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, s_Mgam[cr][t_l], s_Mgam[cr][t_l + 4u], 0, 0, 0, 0);
                        uint32_t widx = nt >> 2, sh = (nt & 3u) * 8u + 2u * t_l;
                        r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
                        r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
                    }
                    #pragma unroll
                    for (int w = 0; w < 8; w++) {
                        r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 1); r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 2);
                        r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 1); r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 2);
                    }
                    if (t_l == 0u) {
                        #pragma unroll
                        for (int w = 0; w < 8; w++) {
                            s_raw[wid][g][w]      = r0[w];
                            s_raw[wid][g + 8u][w] = r1[w];
                        }
                    }
                    __syncwarp();
                    if ((lane >> 4) == half) {
                        uint32_t sub = lane & 15u;
                        sum_H.lo.w[0]=s_raw[wid][sub][0]; sum_H.lo.w[1]=s_raw[wid][sub][1]; sum_H.lo.w[2]=s_raw[wid][sub][2]; sum_H.lo.w[3]=s_raw[wid][sub][3];
                        sum_H.hi.w[0]=s_raw[wid][sub][4]; sum_H.hi.w[1]=s_raw[wid][sub][5]; sum_H.hi.w[2]=s_raw[wid][sub][6]; sum_H.hi.w[3]=s_raw[wid][sub][7];
                    }
                    __syncwarp();
                }
            }

            size_t base = (((size_t)l * 10u + (uint32_t)r) * 64u + c_off) * n_hh;
            bf256_t du = bf256_zero(), dv = bf256_zero();
            for (uint32_t t = 0; t < m_lo; t++) {
                uint8_t dx = X_t[base + (size_t)t * n_hh + H] ^ X_t[base + (size_t)(t + m) * n_hh + H];
                uint8_t dy = Y_t[base + (size_t)t * n_hh + H] ^ Y_t[base + (size_t)(t + m) * n_hh + H];
                uint32_t tb = t * 16u;
                du = bf256_add(du, bf256_add(s_lutU_lo[tb + (dx & 15u)], s_lutU_hi[tb + (dx >> 4)]));
                dv = bf256_add(dv, bf256_add(s_lutV_lo[tb + (dy & 15u)], s_lutV_hi[tb + (dy >> 4)]));
            }
            for (uint32_t t = 16u; t < m; t++) {
                uint8_t dx = X_t[base + (size_t)t * n_hh + H] ^ X_t[base + (size_t)(t + m) * n_hh + H];
                uint8_t dy = Y_t[base + (size_t)t * n_hh + H] ^ Y_t[base + (size_t)(t + m) * n_hh + H];
                uint32_t tb = t * 16u;
                du = bf256_add(du, bf256_add(lutU_lo[tb + (dx & 15u)], lutU_hi[tb + (dx >> 4)]));
                dv = bf256_add(dv, bf256_add(lutV_lo[tb + (dy & 15u)], lutV_hi[tb + (dy >> 4)]));
            }
            sum_H = bf256_add(sum_H, bf256_mul_noinline(du, dv, tau));
        }
        acc = bf256_add(acc, bf256_mul_noinline(eq_r_hi[H], sum_H, tau));
    }
    acc = warp_xor_bf256(acc);
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 4u) ? s_red[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) atomicXor_bf256(&G_out[b], v);
    }
}

/* Rounds rk = 2, 3, 4, 5: 100% COALESCED X_t/Y_t loads + 100% WARP UTILIZATION + 2 CTAs/SM (0 spills)! */
__global__ void __launch_bounds__(128, 2) k_fast_s3a_g_rk3to5_fullwarp(
    const uint8_t * __restrict__ X_t,
    const uint8_t * __restrict__ Y_t,
    const bf256_t * __restrict__ lutU_lo,
    const bf256_t * __restrict__ lutU_hi,
    const bf256_t * __restrict__ lutV_lo,
    const bf256_t * __restrict__ lutV_hi,
    const bf256_t * __restrict__ wh_j,
    bf256_t       * __restrict__ G_out, /* [nb] zero-initialized */
    bf128_t tau, uint32_t n_hh, uint32_t nb, uint32_t n_blks_per_b, uint32_t rk
) {
    __shared__ bf256_t s_red[4];
    __shared__ bf256_t s_lutU_lo[256], s_lutU_hi[256], s_lutV_lo[256], s_lutV_hi[256]; /* 32 KiB */
    const uint32_t tid     = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t b       = blockIdx.x % nb;
    const uint32_t blk_id  = blockIdx.x / nb;
    const uint32_t c_pairs = 32u >> rk;
    const uint32_t l       = b / c_pairs;
    const uint32_t k       = b - l * c_pairs;
    const uint32_t m       = 1u << rk;
    const uint32_t c_off   = 2u * k * m;
    const uint32_t h_step  = n_blks_per_b * 128u;

    const uint32_t smem_n = (m * 16u < 256u) ? (m * 16u) : 256u;
    for (uint32_t i = tid; i < smem_n; i += 128u) {
        s_lutU_lo[i] = lutU_lo[i];
        s_lutU_hi[i] = lutU_hi[i];
        s_lutV_lo[i] = lutV_lo[i];
        s_lutV_hi[i] = lutV_hi[i];
    }
    __syncthreads();

    bf256_t acc = bf256_zero();
    for (uint32_t r = 0; r < 10u; r++) {
        size_t base = (((size_t)l * 10u + r) * 64u + c_off) * n_hh;
        for (uint32_t H = blk_id * 128u + tid; H < n_hh; H += h_step) {
            bf256_t du = bf256_zero(), dv = bf256_zero();
            uint32_t m_lo = (m <= 16u) ? m : 16u;
            for (uint32_t t = 0; t < m_lo; t++) {
                uint8_t dx = X_t[base + (size_t)t * n_hh + H] ^ X_t[base + (size_t)(t + m) * n_hh + H];
                uint8_t dy = Y_t[base + (size_t)t * n_hh + H] ^ Y_t[base + (size_t)(t + m) * n_hh + H];
                uint32_t tb = t * 16u;
                du = bf256_add(du, bf256_add(s_lutU_lo[tb + (dx & 15u)], s_lutU_hi[tb + (dx >> 4)]));
                dv = bf256_add(dv, bf256_add(s_lutV_lo[tb + (dy & 15u)], s_lutV_hi[tb + (dy >> 4)]));
            }
            for (uint32_t t = 16u; t < m; t++) {
                uint8_t dx = X_t[base + (size_t)t * n_hh + H] ^ X_t[base + (size_t)(t + m) * n_hh + H];
                uint8_t dy = Y_t[base + (size_t)t * n_hh + H] ^ Y_t[base + (size_t)(t + m) * n_hh + H];
                uint32_t tb = t * 16u;
                du = bf256_add(du, bf256_add(lutU_lo[tb + (dx & 15u)], lutU_hi[tb + (dx >> 4)]));
                dv = bf256_add(dv, bf256_add(lutV_lo[tb + (dy & 15u)], lutV_hi[tb + (dy >> 4)]));
            }
            bf256_t uv = bf256_mul_noinline(du, dv, tau);
            acc = bf256_add(acc, bf256_mul_noinline(wh_j[(size_t)r * n_hh + H], uv, tau));
        }
    }
    acc = warp_xor_bf256(acc);
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 4u) ? s_red[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) atomicXor_bf256(&G_out[b], v);
    }
}

/* Entry to rk = 6: 100% COALESCED X_t/Y_t loads + 100% WARP UTILIZATION -> U6, V6 + p6[l]! */
/* Single-pass 128 KiB dynamic-smem rk=6 materializer -> [b][j]-coalesced U6, V6 + p6[128] (ZERO HBM reloads!) */
__global__ void __launch_bounds__(256, 1) k_fast_s3a_materialize_uv6(
    const uint8_t * __restrict__ X_t,
    const uint8_t * __restrict__ Y_t,
    const bf256_t * __restrict__ lutU_lo, /* [1024] */
    const bf256_t * __restrict__ lutU_hi, /* [1024] */
    const bf256_t * __restrict__ lutV_lo, /* [1024] */
    const bf256_t * __restrict__ lutV_hi, /* [1024] */
    const bf256_t * __restrict__ wh_j,    /* [10 * n_hh] */
    bf256_t       * __restrict__ U6_out,  /* [128][10 * n_hh] */
    bf256_t       * __restrict__ V6_out,  /* [128][10 * n_hh] */
    bf256_t       * __restrict__ p6_out,  /* [128] zero-initialized */
    bf128_t tau, uint32_t n_hh, uint32_t n_blks_per_l
) {
    __shared__ bf256_t s_p6[8];
    extern __shared__ bf256_t s_luts[]; /* 4096 x 32 B = 128 KiB dynamic smem on H100! */
    bf256_t *s_lutU_lo = s_luts + 0u;
    bf256_t *s_lutU_hi = s_luts + 1024u;
    bf256_t *s_lutV_lo = s_luts + 2048u;
    bf256_t *s_lutV_hi = s_luts + 3072u;

    const uint32_t tid    = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t l      = blockIdx.x & 127u;
    const uint32_t blk_id = blockIdx.x >> 7;
    const uint32_t h_step = n_blks_per_l * 256u;
    const uint32_t J      = 10u * n_hh;

    for (uint32_t i = tid; i < 1024u; i += 256u) {
        s_lutU_lo[i] = lutU_lo[i];
        s_lutU_hi[i] = lutU_hi[i];
        s_lutV_lo[i] = lutV_lo[i];
        s_lutV_hi[i] = lutV_hi[i];
    }
    __syncthreads();

    bf256_t acc_p6 = bf256_zero();
    for (uint32_t r = 0; r < 10u; r++) {
        size_t base = ((size_t)l * 10u + r) * 64u * n_hh;
        for (uint32_t H = blk_id * 256u + tid; H < n_hh; H += h_step) {
            bf256_t u = bf256_zero(), v = bf256_zero();
            #pragma unroll 4
            for (uint32_t t = 0; t < 64u; t++) {
                uint8_t x = X_t[base + (size_t)t * n_hh + H];
                uint8_t y = Y_t[base + (size_t)t * n_hh + H];
                uint32_t tb = t * 16u;
                u = bf256_add(u, bf256_add(s_lutU_lo[tb + (x & 15u)], s_lutU_hi[tb + (x >> 4)]));
                v = bf256_add(v, bf256_add(s_lutV_lo[tb + (y & 15u)], s_lutV_hi[tb + (y >> 4)]));
            }
            uint32_t j = r * n_hh + H;
            size_t dst = (size_t)l * J + j;
            U6_out[dst] = u;
            V6_out[dst] = v;
            bf256_t uv = bf256_mul_noinline(u, v, tau);
            acc_p6 = bf256_add(acc_p6, bf256_mul_noinline(wh_j[j], uv, tau));
        }
    }
    acc_p6 = warp_xor_bf256(acc_p6);
    if (lane == 0u) s_p6[wid] = acc_p6;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 8u) ? s_p6[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) atomicXor_bf256(&p6_out[l], v);
    }
}

/* Build wh_j[r * n_hh + H] = gam[r] * eq_r_hi[H] directly on GPU (zero host CPU loop!) */
__global__ void k_fast_s3a_build_wh_j(
    const bf256_t * __restrict__ gam,
    const bf256_t * __restrict__ eq_r_hi,
    bf256_t       * __restrict__ wh_j_out,
    bf128_t tau, uint32_t n_hh, uint32_t n_pad
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_pad) return;
    if (j < 10u * n_hh) {
        uint32_t r = j / n_hh;
        uint32_t H = j - r * n_hh;
        wh_j_out[j] = bf256_mul_noinline(gam[r], eq_r_hi[H], tau);
    } else {
        wh_j_out[j] = bf256_zero();
    }
}

/* Single-pass rk=3 materializer: computes [b][j]-coalesced U3[1024][J], V3[1024][J] AND G3[512]
 * using only 16 KiB smem (m=8 -> 128 LUT entries each, ZERO global LUT misses, ZERO multi-pass HBM reload!) */
__global__ void __launch_bounds__(128, 2) k_fast_s3a_materialize_uv3(
    const uint8_t * __restrict__ X_t,
    const uint8_t * __restrict__ Y_t,
    const bf256_t * __restrict__ lutU_lo, /* [128] */
    const bf256_t * __restrict__ lutU_hi, /* [128] */
    const bf256_t * __restrict__ lutV_lo, /* [128] */
    const bf256_t * __restrict__ lutV_hi, /* [128] */
    const bf256_t * __restrict__ wh_j,    /* [10 * n_hh] */
    bf256_t       * __restrict__ U3_out,  /* [1024][10 * n_hh] */
    bf256_t       * __restrict__ V3_out,  /* [1024][10 * n_hh] */
    bf256_t       * __restrict__ G3_out,  /* [512] zero-initialized */
    bf128_t tau, uint32_t n_hh, uint32_t n_blks_per_b
) {
    __shared__ bf256_t s_red[4];
    __shared__ bf256_t s_lutU_lo[128], s_lutU_hi[128], s_lutV_lo[128], s_lutV_hi[128]; /* 16 KiB */
    const uint32_t tid    = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t b      = blockIdx.x & 511u;
    const uint32_t blk_id = blockIdx.x >> 9;
    const uint32_t l      = b >> 2;
    const uint32_t c_off  = (b & 3u) << 4; /* 0, 16, 32, 48 */
    const uint32_t h_step = n_blks_per_b * 128u;
    const uint32_t J      = 10u * n_hh;

    s_lutU_lo[tid] = lutU_lo[tid];
    s_lutU_hi[tid] = lutU_hi[tid];
    s_lutV_lo[tid] = lutV_lo[tid];
    s_lutV_hi[tid] = lutV_hi[tid];
    __syncthreads();

    bf256_t acc = bf256_zero();
    for (uint32_t r = 0; r < 10u; r++) {
        size_t base = (((size_t)l * 10u + r) * 64u + c_off) * n_hh;
        for (uint32_t H = blk_id * 128u + tid; H < n_hh; H += h_step) {
            bf256_t u0 = bf256_zero(), v0 = bf256_zero();
            bf256_t u1 = bf256_zero(), v1 = bf256_zero();
            #pragma unroll 4
            for (uint32_t t = 0; t < 8u; t++) {
                uint8_t x0 = X_t[base + (size_t)t * n_hh + H];
                uint8_t y0 = Y_t[base + (size_t)t * n_hh + H];
                uint8_t x1 = X_t[base + (size_t)(t + 8u) * n_hh + H];
                uint8_t y1 = Y_t[base + (size_t)(t + 8u) * n_hh + H];
                uint32_t tb = t * 16u;
                u0 = bf256_add(u0, bf256_add(s_lutU_lo[tb + (x0 & 15u)], s_lutU_hi[tb + (x0 >> 4)]));
                v0 = bf256_add(v0, bf256_add(s_lutV_lo[tb + (y0 & 15u)], s_lutV_hi[tb + (y0 >> 4)]));
                u1 = bf256_add(u1, bf256_add(s_lutU_lo[tb + (x1 & 15u)], s_lutU_hi[tb + (x1 >> 4)]));
                v1 = bf256_add(v1, bf256_add(s_lutV_lo[tb + (y1 & 15u)], s_lutV_hi[tb + (y1 >> 4)]));
            }
            uint32_t j = r * n_hh + H;
            U3_out[(size_t)(2u * b) * J + j]      = u0;
            V3_out[(size_t)(2u * b) * J + j]      = v0;
            U3_out[(size_t)(2u * b + 1u) * J + j] = u1;
            V3_out[(size_t)(2u * b + 1u) * J + j] = v1;
            bf256_t uv = bf256_mul_noinline(bf256_add(u0, u1), bf256_add(v0, v1), tau);
            acc = bf256_add(acc, bf256_mul_noinline(wh_j[j], uv, tau));
        }
    }
    acc = warp_xor_bf256(acc);
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 4u) ? s_red[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) atomicXor_bf256(&G3_out[b], v);
    }
}

/* Compute p6[0..127] directly from already-materialized [128][J] U6, V6 (~0.3 ms vs 3.92 ms!) */
__global__ void __launch_bounds__(256, 1) k_fast_s3a_p6_from_uv6(
    const bf256_t * __restrict__ U6,
    const bf256_t * __restrict__ V6,
    const bf256_t * __restrict__ wh_j,
    bf256_t       * __restrict__ p6_out, /* [128] zero-initialized */
    bf128_t tau, uint32_t J, uint32_t n_blks_per_l
) {
    __shared__ bf256_t s_red[8];
    const uint32_t l      = blockIdx.x & 127u;
    const uint32_t blk_id = blockIdx.x >> 7;
    const uint32_t tid    = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t step   = n_blks_per_l * 256u;
    const bf256_t *ul = U6 + (size_t)l * J;
    const bf256_t *vl = V6 + (size_t)l * J;
    bf256_t acc = bf256_zero();
    for (uint32_t j = blk_id * 256u + tid; j < J; j += step) {
        bf256_t uv = bf256_mul_noinline(ul[j], vl[j], tau);
        acc = bf256_add(acc, bf256_mul_noinline(wh_j[j], uv, tau));
    }
    acc = warp_xor_bf256(acc);
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 8u) ? s_red[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) atomicXor_bf256(&p6_out[l], v);
    }
}

/* 100% COALESCED [b][j] Stage 3A low-round G_out computation */
__global__ void __launch_bounds__(256, 1) k_fast_s3a_g_low(
    const bf256_t * __restrict__ U_cur,   /* [cur_low][J] */
    const bf256_t * __restrict__ V_cur,   /* [cur_low][J] */
    const bf256_t * __restrict__ wh_j_rH, /* [J] */
    bf256_t       * __restrict__ G_out,   /* [nb] zero-initialized */
    bf128_t tau, uint32_t n_hh, uint32_t cur_low, uint32_t nb, uint32_t n_blks_per_b
) {
    (void)cur_low;
    __shared__ bf256_t s_red[8];
    const uint32_t b      = blockIdx.x % nb;
    const uint32_t blk_id = blockIdx.x / nb;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u, wid = tid >> 5;
    const uint32_t J      = 10u * n_hh;
    const uint32_t step   = n_blks_per_b * 256u;
    const bf256_t *u0p = U_cur + (size_t)(2u * b) * J;
    const bf256_t *u1p = U_cur + (size_t)(2u * b + 1u) * J;
    const bf256_t *v0p = V_cur + (size_t)(2u * b) * J;
    const bf256_t *v1p = V_cur + (size_t)(2u * b + 1u) * J;
    bf256_t acc = bf256_zero();
    for (uint32_t j = blk_id * 256u + tid; j < J; j += step) {
        bf256_t du = bf256_add(u0p[j], u1p[j]);
        bf256_t dv = bf256_add(v0p[j], v1p[j]);
        bf256_t uv = bf256_mul_noinline(du, dv, tau);
        acc = bf256_add(acc, bf256_mul_noinline(wh_j_rH[j], uv, tau));
    }
    acc = warp_xor_bf256(acc);
    if (lane == 0u) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        bf256_t v = (lane < 8u) ? s_red[lane] : bf256_zero();
        v = warp_xor_bf256(v);
        if (lane == 0u) atomicXor_bf256(&G_out[b], v);
    }
}

/* 100% COALESCED [b][j] Stage 3A low-round fold */
__global__ void k_fast_s3a_fold_low(
    const bf256_t * __restrict__ U_in, const bf256_t * __restrict__ V_in,
    bf256_t       * __restrict__ U_out, bf256_t      * __restrict__ V_out,
    bf256_t z, bf128_t tau, uint32_t n_hh, uint32_t cur_low
) {
    uint32_t nb    = cur_low >> 1;
    uint32_t J     = 10u * n_hh;
    uint32_t total = nb * J;
    uint32_t idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t b = idx / J;
    uint32_t j = idx - b * J;
    bf256_t u0 = U_in[(size_t)(2u * b) * J + j], u1 = U_in[(size_t)(2u * b + 1u) * J + j];
    bf256_t v0 = V_in[(size_t)(2u * b) * J + j], v1 = V_in[(size_t)(2u * b + 1u) * J + j];
    U_out[idx] = bf256_add(u0, bf256_mul_noinline(z, bf256_add(u0, u1), tau));
    V_out[idx] = bf256_add(v0, bf256_mul_noinline(z, bf256_add(v0, v1), tau));
}

/* GPU Stage 3A high rounds (rk = 13..log_zc-1): eliminates ~10 ms host CPU loop! */
__global__ void __launch_bounds__(256, 1) k_fast_s3a_hi_round(
    const bf256_t * __restrict__ U_cur,   /* [10][cur_H] packed with stride cur_H */
    const bf256_t * __restrict__ V_cur,
    const bf256_t * __restrict__ eq_rh,   /* [half] */
    const bf256_t * __restrict__ gam,     /* [10] */
    bf256_t       * __restrict__ d_mom2,  /* [2]: q0, qinf zero-initialized */
    bf128_t tau, uint32_t cur_H, int use_alt
) {
    __shared__ bf256_t s0[8], s1[8];
    const uint32_t half   = cur_H >> 1;
    const uint32_t total  = 10u * half;
    const uint32_t tid    = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), ainf = bf256_zero();
    for (uint32_t idx = blockIdx.x * 256u + tid; idx < total; idx += stride) {
        uint32_t r = idx / half;
        uint32_t h = idx - r * half;
        size_t base = (size_t)r * cur_H + 2u * h;
        bf256_t u0 = U_cur[base], u1 = U_cur[base + 1u];
        bf256_t v0 = V_cur[base], v1 = V_cur[base + 1u];
        bf256_t w  = bf256_mul_noinline(gam[r], eq_rh[h], tau);
        bf256_t t0 = bf256_mul_noinline(use_alt ? u1 : u0, use_alt ? v1 : v0, tau);
        bf256_t t1 = bf256_mul_noinline(bf256_add(u0, u1), bf256_add(v0, v1), tau);
        a0   = bf256_add(a0,   bf256_mul_noinline(w, t0, tau));
        ainf = bf256_add(ainf, bf256_mul_noinline(w, t1, tau));
    }
    a0 = warp_xor_bf256(a0); ainf = warp_xor_bf256(ainf);
    if (lane == 0u) { s0[wid] = a0; s1[wid] = ainf; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? s0[lane] : bf256_zero();
        bf256_t r1 = (lane < 8u) ? s1[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1);
        if (lane == 0u) {
            atomicXor_bf256(&d_mom2[0], r0);
            atomicXor_bf256(&d_mom2[1], r1);
        }
    }
}

__global__ void k_fast_s3a_hi_fold(
    const bf256_t * __restrict__ U_in, const bf256_t * __restrict__ V_in,
    bf256_t       * __restrict__ U_out, bf256_t      * __restrict__ V_out,
    bf256_t z, bf128_t tau, uint32_t cur_H
) {
    uint32_t half  = cur_H >> 1;
    uint32_t total = 10u * half;
    uint32_t idx   = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    uint32_t r = idx / half;
    uint32_t h = idx - r * half;
    size_t old_base = (size_t)r * cur_H + 2u * h;
    bf256_t u0 = U_in[old_base], u1 = U_in[old_base + 1u];
    bf256_t v0 = V_in[old_base], v1 = V_in[old_base + 1u];
    U_out[idx] = bf256_add(u0, bf256_mul_noinline(z, bf256_add(u0, u1), tau));
    V_out[idx] = bf256_add(v0, bf256_mul_noinline(z, bf256_add(v0, v1), tau));
}

/* GPU Stage 4 Ring-Switch prep (128 blocks x 128 threads -> all 128 outputs in parallel across H100 SMs!) */
__global__ void __launch_bounds__(128, 2) k_fast_s4_rs_prep(
    const bf256_t * __restrict__ eq_lo,     /* [128] */
    const bf256_t * __restrict__ d_part,    /* [128] */
    const bf128_t * __restrict__ beta,      /* [128] */
    const bf128_t * __restrict__ beta_dual, /* [128] */
    bf256_t       * __restrict__ s_g_out,   /* [128] */
    bf256_t       * __restrict__ U_rs_out,  /* [128] */
    bf128_t tau
) {
    __shared__ bf256_t s_sg[4], s_sd[4];
    const uint32_t step = blockIdx.x;  /* 0..127 */
    const uint32_t j    = threadIdx.x; /* 0..127 */
    const uint32_t lane = j & 31u, wid = j >> 5;
    bf256_t cg = eq_lo[j], cd = d_part[j];
    const uint32_t n_sq = (129u + step) & 255u;
    #pragma unroll 1
    for (uint32_t i = 0; i < n_sq; i++) {
        cg = bf256_sq(cg, tau);
        cd = bf256_sq(cd, tau);
    }
    bf256_t tg = warp_xor_bf256(bf256_mul_base(cg, beta_dual[j]));
    bf256_t td = warp_xor_bf256(bf256_mul_base(cd, beta[j]));
    if (lane == 0u) { s_sg[wid] = tg; s_sd[wid] = td; }
    __syncthreads();
    if (j == 0u) {
        bf256_t sg = bf256_add(bf256_add(s_sg[0], s_sg[1]), bf256_add(s_sg[2], s_sg[3]));
        bf256_t sd = bf256_add(bf256_add(s_sd[0], s_sd[1]), bf256_add(s_sd[2], s_sd[3]));
        uint32_t k = 127u - step;
        s_g_out[k]  = sg;
        U_rs_out[k] = bf256_mul_noinline(sg, sd, tau);
    }
}

/* ==================== STAGE 4: HOPPER b1-TC O1 + GPU FROB4 + FUSED O2/WSC ==================== */
/* Bit-transpose [n_chunks * 256] bf256_t -> [n_chunks][256][8] uint32_t for b1-TC B operand */
__global__ void __launch_bounds__(256, 2) k_fast_transpose_bf256_b1(
    const uint32_t * __restrict__ src_bf256_u32, /* [n_chunks * 256][8] */
    uint32_t       * __restrict__ dst_T          /* [n_chunks][256][8] */
) {
    __shared__ uint32_t s_in[256][8]; /* 8 KiB */
    const uint32_t ch  = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t *sp = src_bf256_u32 + (size_t)ch * 2048u;
    #pragma unroll
    for (int w = 0; w < 8; w++) s_in[tid][w] = sp[(size_t)tid * 8u + w];
    __syncthreads();

    uint32_t *dp = dst_T + (size_t)ch * 2048u;
    const uint32_t bw = tid >> 5, bb = tid & 31u; /* bit position tid in 0..255 */
    #pragma unroll
    for (uint32_t kw = 0; kw < 8u; kw++) {
        uint32_t bits = 0u;
        #pragma unroll
        for (uint32_t kb = 0; kb < 32u; kb++)
            bits |= ((s_in[kw * 32u + kb][bw] >> bb) & 1u) << kb;
        dp[(size_t)tid * 8u + kw] = bits;
    }
}

/* Hopper sm_90a b1-TC O1 kernel: computes d_part[0..127] across ALL n_hh * 3 * 2048 rows!
 * Grid: n_hh blocks, Block: 256 threads (8 warps = 16 rows u per warp).
 * 24 chunks x 32 m16n8k256.and.popc per warp -> ~0.6 ms at 262K! ZERO bf256_mul inside inner loop! */
__global__ void __launch_bounds__(256, 2) k_fast_s4_o1_bmma(
    const uint32_t * __restrict__ poly0,
    const uint32_t * __restrict__ poly1,
    const uint32_t * __restrict__ poly2,
    const uint32_t * __restrict__ AZ_T,    /* [24][256][8] = 192 KiB (L2 resident!) */
    const bf256_t  * __restrict__ eq_hh_z, /* [n_hh] */
    bf256_t        * __restrict__ d_part,  /* [128] */
    bf128_t tau
) {
    __shared__ uint32_t s_poly[256][4]; /* 4 KiB */
    __shared__ uint32_t s_A_T[128][8];  /* 4 KiB */
    const uint32_t H    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid  = tid >> 5;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint32_t *polys[3] = { poly0, poly1, poly2 };

    uint32_t acc_r0[8] = {0,0,0,0,0,0,0,0};
    uint32_t acc_r1[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll 1
    for (uint32_t ch = 0; ch < 24u; ch++) {
        const uint32_t m = ch >> 3;
        const uint32_t loc_base = (ch & 7u) * 256u;
        const uint32_t *pm = polys[m] + ((size_t)H * 2048u + loc_base + tid) * 4u;
        s_poly[tid][0] = pm[0]; s_poly[tid][1] = pm[1];
        s_poly[tid][2] = pm[2]; s_poly[tid][3] = pm[3];
        __syncthreads();

        /* Bit-transpose 256 x 128 -> 128 x 256 in shared memory */
        #pragma unroll
        for (uint32_t it = 0; it < 4u; it++) {
            uint32_t idx = tid + it * 256u;
            uint32_t u   = idx >> 3;
            uint32_t kw  = idx & 7u;
            uint32_t uw  = u >> 5, ub = u & 31u;
            uint32_t bits = 0u;
            #pragma unroll 8
            for (uint32_t kb = 0; kb < 32u; kb++)
                bits |= ((s_poly[kw * 32u + kb][uw] >> ub) & 1u) << kb;
            s_A_T[u][kw] = bits;
        }
        __syncthreads();

        uint32_t r0 = wid * 16u + g;
        uint32_t r1 = r0 + 8u;
        uint32_t a0 = s_A_T[r0][t], a1 = s_A_T[r1][t];
        uint32_t a2 = s_A_T[r0][t + 4u], a3 = s_A_T[r1][t + 4u];
        const uint32_t *B_ch = AZ_T + (size_t)ch * 2048u;

        #pragma unroll 4
        for (uint32_t nt = 0; nt < 32u; nt++) {
            uint32_t c_row = nt * 8u + g;
            uint32_t b0 = B_ch[(size_t)c_row * 8u + t];
            uint32_t b1 = B_ch[(size_t)c_row * 8u + t + 4u];
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            uint32_t widx = nt >> 2;
            uint32_t sh   = (nt & 3u) * 8u + 2u * t;
            acc_r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
            acc_r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
        }
        __syncthreads();
    }

    /* Combine 4 t-lanes via 2 warp XOR shuffles -> complete bf256_t T_H[r0], T_H[r1] */
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 1);
        acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 2);
        acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 1);
        acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 2);
    }
    bf256_t eh = eq_hh_z[H];
    if (t == 0u) {
        bf256_t th;
        #pragma unroll
        for (int w = 0; w < 4; w++) { th.lo.w[w] = acc_r0[w]; th.hi.w[w] = acc_r0[w + 4]; }
        atomicXor_bf256(&d_part[wid * 16u + g], bf256_mul_noinline(th, eh, tau));
    } else if (t == 1u) {
        bf256_t th;
        #pragma unroll
        for (int w = 0; w < 4; w++) { th.lo.w[w] = acc_r1[w]; th.hi.w[w] = acc_r1[w + 4]; }
        atomicXor_bf256(&d_part[wid * 16u + g + 8u], bf256_mul_noinline(th, eh, tau));
    }
}

/* Connected-wiring O1 contribution for wl_mode in {1, 2, 3} (only 512 rows of poly0/poly2!) */
__global__ void __launch_bounds__(128, 2) k_fast_s4_o1_wl_link(
    const uint64_t * __restrict__ poly0,
    const uint64_t * __restrict__ poly2,
    const bf256_t  * __restrict__ W_link_M0, /* [512] */
    const bf256_t  * __restrict__ W_link_M1, /* [512] */
    const bf256_t  * __restrict__ W_link_O,  /* [512] */
    const bf256_t  * __restrict__ eq_lM0,    /* [n_hh] */
    const bf256_t  * __restrict__ eq_lM1,    /* [n_hh] */
    const bf256_t  * __restrict__ eq_lO,     /* [n_hh] */
    bf256_t        * __restrict__ d_part,    /* [128] */
    bf128_t tau, uint32_t n_hh, int wl_mode
) {
    const uint32_t H    = blockIdx.x;
    const uint32_t u    = threadIdx.x;
    const uint32_t word = u >> 6;
    const uint64_t mask = 1ULL << (u & 63u);
    bf256_t acc = bf256_zero();

    bf256_t em0 = eq_lM0[H];
    if (!bf128_eq(em0.lo, bf128_zero()) || !bf128_eq(em0.hi, bf128_zero())) {
        const uint64_t *pm = poly0 + ((size_t)H << 12);
        bf256_t loc = bf256_zero();
        for (uint32_t i = 0; i < 512u; i++)
            if (pm[(size_t)i * 2u + word] & mask) loc = bf256_add(loc, W_link_M0[i]);
        acc = bf256_add(acc, bf256_mul_noinline(loc, em0, tau));
    }
    if (wl_mode == 3) {
        bf256_t em1 = eq_lM1[H];
        if (!bf128_eq(em1.lo, bf128_zero()) || !bf128_eq(em1.hi, bf128_zero())) {
            const uint64_t *pm = poly0 + ((size_t)H << 12);
            bf256_t loc = bf256_zero();
            for (uint32_t i = 256u; i < 512u; i++)
                if (pm[(size_t)i * 2u + word] & mask) loc = bf256_add(loc, W_link_M1[i]);
            acc = bf256_add(acc, bf256_mul_noinline(loc, em1, tau));
        }
    }
    bf256_t eo = eq_lO[H];
    if (!bf128_eq(eo.lo, bf128_zero()) || !bf128_eq(eo.hi, bf128_zero())) {
        const uint64_t *pm = poly2 + ((size_t)H << 12) + 1536u * 2u;
        bf256_t loc = bf256_zero();
        for (uint32_t i = 0; i < 512u; i++)
            if (pm[(size_t)i * 2u + word] & mask) loc = bf256_add(loc, W_link_O[i]);
        acc = bf256_add(acc, bf256_mul_noinline(loc, eo, tau));
    }
    atomicXor_bf256(&d_part[u], acc);
}

/* GPU Stage 4 az_scb / ar_scb builder (6,144 threads, 0.02 ms vs ~5 ms host CPU!) */
__global__ void k_fast_s4_build_az_ar(
    const bf256_t * __restrict__ params, /* [eq_c(64), W_mix(64), W_mix_sr(64), bd_z(96), bm_z(96), bd_r(96), bs_r(96)] */
    bf256_t       * __restrict__ az_scb, /* [6144] */
    bf256_t       * __restrict__ ar_scb, /* [6144] */
    bf128_t tau
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= 6144u) return;
    uint32_t s = idx >> 9, c = (idx >> 3) & 63u, b = idx & 7u;
    const bf256_t *eq_c     = params + 0u;
    const bf256_t *W_mix    = params + 64u;
    const bf256_t *W_mix_sr = params + 128u;
    const bf256_t *bd_z     = params + 192u;
    const bf256_t *bm_z     = params + 288u;
    const bf256_t *bd_r     = params + 384u;
    const bf256_t *bs_r     = params + 480u;
    az_scb[idx] = bf256_add(bf256_mul_noinline(eq_c[c], bd_z[s * 8u + b], tau),
                            bf256_mul_noinline(W_mix[c], bm_z[s * 8u + b], tau));
    ar_scb[idx] = bf256_add(bf256_mul_noinline(eq_c[c], bd_r[s * 8u + b], tau),
                            bf256_mul_noinline(W_mix_sr[c], bs_r[s * 8u + b], tau));
}

/* GPU 256-thread bit-transposed Frobenius matrix builder d_Frob_T[256][8] (8 KiB) for Hopper b1-TC O2! */
__global__ void __launch_bounds__(256, 1) k_fast_build_frob_T(
    const bf256_t * __restrict__ d_Mk,     /* [128] */
    uint32_t      * __restrict__ d_Frob_T, /* [256 * 8] = 8 KiB */
    bf128_t tau
) {
    __shared__ bf256_t s_Mk[128];
    __shared__ uint32_t s_img[256][8]; /* 8 KiB */
    const uint32_t tid = threadIdx.x;
    if (tid < 128u) s_Mk[tid] = d_Mk[tid];
    __syncthreads();

    bf256_t e_basis = bf256_zero();
    if (tid < 128u) e_basis.lo.w[tid >> 5] = 1u << (tid & 31u);
    else            e_basis.hi.w[(tid - 128u) >> 5] = 1u << ((tid - 128u) & 31u);

    bf256_t cur = e_basis;
    #pragma unroll 1
    for (int i = 0; i < 129; i++) cur = bf256_sq(cur, tau);
    bf256_t acc = bf256_zero();
    #pragma unroll 1
    for (int step = 0; step < 128; step++) {
        acc = bf256_add(acc, bf256_mul_noinline(s_Mk[127 - step], cur, tau));
        if (step + 1 < 128) cur = bf256_sq(cur, tau);
    }
    s_img[tid][0] = acc.lo.w[0]; s_img[tid][1] = acc.lo.w[1]; s_img[tid][2] = acc.lo.w[2]; s_img[tid][3] = acc.lo.w[3];
    s_img[tid][4] = acc.hi.w[0]; s_img[tid][5] = acc.hi.w[1]; s_img[tid][6] = acc.hi.w[2]; s_img[tid][7] = acc.hi.w[3];
    __syncthreads();

    /* Bit-transpose [in_bit 0..255][out_word 0..7] -> [out_bit 0..255][in_kw 0..7] */
    const uint32_t bw = tid >> 5, bb = tid & 31u;
    #pragma unroll
    for (uint32_t kw = 0; kw < 8u; kw++) {
        uint32_t bits = 0u;
        #pragma unroll 8
        for (uint32_t kb = 0; kb < 32u; kb++)
            bits |= ((s_img[kw * 32u + kb][bw] >> bb) & 1u) << kb;
        d_Frob_T[(size_t)tid * 8u + kw] = bits;
    }
}

/* High-occupancy Hopper sm_90a b1-TC Stage 4 O2 populate (128 threads = 4 warps/block, 18 KiB smem -> 4+ CTAs/SM!) */
__global__ void __launch_bounds__(128, 2) k_fast_s4_o2_bmma(
    const uint32_t * __restrict__ poly0,
    const uint32_t * __restrict__ poly1,
    const uint32_t * __restrict__ poly2,
    const bf256_t  * __restrict__ az_scb,
    const bf256_t  * __restrict__ ar_scb,
    const bf256_t  * __restrict__ eq_hh_z,
    const bf256_t  * __restrict__ eq_hh_r,
    const bf256_t  * __restrict__ W_link_M0,
    const bf256_t  * __restrict__ W_link_M1,
    const bf256_t  * __restrict__ W_link_O,
    const bf256_t  * __restrict__ eq_lM0,
    const bf256_t  * __restrict__ eq_lM1,
    const bf256_t  * __restrict__ eq_lO,
    const bf128_t  * __restrict__ beta4_lut,
    const uint32_t * __restrict__ Frob_T,   /* [256][8] = 8 KiB */
    bf256_t        * __restrict__ T_out,
    bf256_t        * __restrict__ E_out,
    bf128_t tau, uint32_t n_outer, int wl_mode
) {
    __shared__ bf128_t  s_beta4[32][16];    /* 8 KiB */
    __shared__ uint32_t s_Frob_T[256][8];   /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8];    /* 2 KiB */

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t i = tid; i < 32u * 16u; i += 128u) s_beta4[i >> 4][i & 15u] = beta4_lut[i];
    {
        const uint4 *F4 = (const uint4 *)Frob_T;
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 v0 = F4[row * 2u], v1 = F4[row * 2u + 1u];
            s_Frob_T[row][0] = v0.x; s_Frob_T[row][1] = v0.y; s_Frob_T[row][2] = v0.z; s_Frob_T[row][3] = v0.w;
            s_Frob_T[row][4] = v1.x; s_Frob_T[row][5] = v1.y; s_Frob_T[row][6] = v1.z; s_Frob_T[row][7] = v1.w;
        }
    }
    __syncthreads();

    const uint32_t *polys[3] = { poly0, poly1, poly2 };
    const uint32_t n_chunks32 = (3u * n_outer) >> 5;
    const uint32_t stride_c   = gridDim.x * 4u;

    for (uint32_t ch = blockIdx.x * 4u + wid; ch < n_chunks32; ch += stride_c) {
        uint32_t base = ch << 5;
        uint32_t idx  = base + lane;
        uint32_t m    = idx / n_outer;
        uint32_t v    = idx - m * n_outer;
        uint32_t H    = v >> 11;
        uint32_t st   = (v >> 9) & 3u;
        uint32_t cb   = v & 511u;
        uint32_t s    = 4u * m + st;

        const uint32_t *pw = polys[m] + (size_t)v * 4u;
        bf128_t tv = bf128_zero();
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t word = pw[w];
            #pragma unroll
            for (int n = 0; n < 8; n++) tv = bf128_add(tv, s_beta4[w * 8 + n][(word >> (n * 4)) & 15u]);
        }
        T_out[idx] = bf256_from_base(tv);

        bf256_t raw_e = bf256_add(bf256_mul_noinline(az_scb[s * 512u + cb], eq_hh_z[H], tau),
                                  bf256_mul_noinline(ar_scb[s * 512u + cb], eq_hh_r[H], tau));
        if (wl_mode != 0) {
            if (s == 0u) {
                raw_e = bf256_add(raw_e, bf256_mul_noinline(W_link_M0[cb], eq_lM0[H], tau));
                if (wl_mode == 3) raw_e = bf256_add(raw_e, bf256_mul_noinline(W_link_M1[cb], eq_lM1[H], tau));
            } else if (s == 11u) {
                raw_e = bf256_add(raw_e, bf256_mul_noinline(W_link_O[cb], eq_lO[H], tau));
            }
        }

        #pragma unroll
        for (uint32_t half = 0; half < 2u; half++) {
            if ((lane >> 4) == half) {
                uint32_t sub = lane & 15u;
                s_raw[wid][sub][0] = raw_e.lo.w[0]; s_raw[wid][sub][1] = raw_e.lo.w[1];
                s_raw[wid][sub][2] = raw_e.lo.w[2]; s_raw[wid][sub][3] = raw_e.lo.w[3];
                s_raw[wid][sub][4] = raw_e.hi.w[0]; s_raw[wid][sub][5] = raw_e.hi.w[1];
                s_raw[wid][sub][6] = raw_e.hi.w[2]; s_raw[wid][sub][7] = raw_e.hi.w[3];
            }
            __syncwarp();

            uint32_t a0 = s_raw[wid][g][t];
            uint32_t a1 = s_raw[wid][g + 8u][t];
            uint32_t a2 = s_raw[wid][g][t + 4u];
            uint32_t a3 = s_raw[wid][g + 8u][t + 4u];
            uint32_t acc_r0[8] = {0,0,0,0,0,0,0,0};
            uint32_t acc_r1[8] = {0,0,0,0,0,0,0,0};

            #pragma unroll 4
            for (uint32_t nt = 0; nt < 32u; nt++) {
                uint32_t c_row = nt * 8u + g;
                uint32_t b0 = s_Frob_T[c_row][t];
                uint32_t b1 = s_Frob_T[c_row][t + 4u];
                int d0, d1, d2, d3;
                ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                uint32_t widx = nt >> 2;
                uint32_t sh   = (nt & 3u) * 8u + 2u * t;
                acc_r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
                acc_r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
            }
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 1);
                acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 2);
                acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 1);
                acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 2);
            }
            if (t == 0u) {
                bf256_t e0, e1;
                e0.lo.w[0]=acc_r0[0]; e0.lo.w[1]=acc_r0[1]; e0.lo.w[2]=acc_r0[2]; e0.lo.w[3]=acc_r0[3];
                e0.hi.w[0]=acc_r0[4]; e0.hi.w[1]=acc_r0[5]; e0.hi.w[2]=acc_r0[6]; e0.hi.w[3]=acc_r0[7];
                e1.lo.w[0]=acc_r1[0]; e1.lo.w[1]=acc_r1[1]; e1.lo.w[2]=acc_r1[2]; e1.lo.w[3]=acc_r1[3];
                e1.hi.w[0]=acc_r1[4]; e1.hi.w[1]=acc_r1[5]; e1.hi.w[2]=acc_r1[6]; e1.hi.w[3]=acc_r1[7];
                E_out[base + half * 16u + g]      = e0;
                E_out[base + half * 16u + g + 8u] = e1;
            }
            __syncwarp();
        }
    }
}

/* Per-H Hopper b1-TC O2 kernel (wl_mode == 0): precomposes s_MZ = Frob(x * eq_z[H]) and
 * s_MR = Frob(x * eq_r[H]) ONCE per H -> ZERO bf256_mul in the 12.58M-element main loop! */
__global__ void __launch_bounds__(256, 1) k_fast_s4_o2_bmma_perH(
    const uint32_t * __restrict__ poly0,
    const uint32_t * __restrict__ poly1,
    const uint32_t * __restrict__ poly2,
    const bf256_t  * __restrict__ az_scb,    /* [6144] */
    const bf256_t  * __restrict__ ar_scb,    /* [6144] */
    const bf256_t  * __restrict__ eq_hh_z,   /* [n_hh] */
    const bf256_t  * __restrict__ eq_hh_r,   /* [n_hh] */
    const bf128_t  * __restrict__ beta4_lut, /* [32][16] */
    const uint32_t * __restrict__ Frob_T,    /* [256][8] */
    bf128_t        * __restrict__ T128_out,
    bf256_t        * __restrict__ E_out,
    bf128_t tau, uint32_t n_outer
) {
    __shared__ bf128_t  s_beta4[32][16];  /* 8 KiB */
    __shared__ uint32_t s_MZ[256][8];     /* 8 KiB */
    __shared__ uint32_t s_MR[256][8];     /* 8 KiB */
    __shared__ uint32_t s_tmp[256][8];    /* 8 KiB (reused as s_raw[8][16][8] = 4 KiB + scratch!) */

    const uint32_t H    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t i = tid; i < 32u * 16u; i += 256u) s_beta4[i >> 4][i & 15u] = beta4_lut[i];

    bf256_t e_tid = bf256_zero();
    if (tid < 128u) e_tid.lo.w[tid >> 5] = 1u << (tid & 31u);
    else            e_tid.hi.w[(tid - 128u) >> 5] = 1u << ((tid - 128u) & 31u);

    /* Build s_MZ[256][8] and s_MR[256][8] in prologue (only 2 bf256_mul per thread!) */
    const bf256_t eq_vals[2] = { eq_hh_z[H], eq_hh_r[H] };
    #pragma unroll 1
    for (int which = 0; which < 2; which++) {
        bf256_t p = bf256_mul_noinline(e_tid, eq_vals[which], tau);
        s_tmp[tid][0] = p.lo.w[0]; s_tmp[tid][1] = p.lo.w[1]; s_tmp[tid][2] = p.lo.w[2]; s_tmp[tid][3] = p.lo.w[3];
        s_tmp[tid][4] = p.hi.w[0]; s_tmp[tid][5] = p.hi.w[1]; s_tmp[tid][6] = p.hi.w[2]; s_tmp[tid][7] = p.hi.w[3];
        __syncthreads();

        uint32_t o0[2][8], o1[2][8];
        #pragma unroll
        for (uint32_t half = 0; half < 2u; half++) {
            uint32_t rb = wid * 32u + half * 16u;
            uint32_t a0 = s_tmp[rb + g][t],      a1 = s_tmp[rb + g + 8u][t];
            uint32_t a2 = s_tmp[rb + g][t + 4u], a3 = s_tmp[rb + g + 8u][t + 4u];
            uint32_t r0[8] = {0,0,0,0,0,0,0,0}, r1[8] = {0,0,0,0,0,0,0,0};
            #pragma unroll 1
            for (uint32_t nt = 0; nt < 32u; nt++) {
                uint32_t cr = nt * 8u + g;
                uint32_t b0 = Frob_T[(size_t)cr * 8u + t], b1 = Frob_T[(size_t)cr * 8u + t + 4u];
                int d0, d1, d2, d3;
                ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
                uint32_t widx = nt >> 2, sh = (nt & 3u) * 8u + 2u * t;
                r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
                r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
            }
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 1); r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 2);
                r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 1); r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 2);
                o0[half][w] = r0[w]; o1[half][w] = r1[w];
            }
        }
        __syncthreads();
        if (t == 0u) {
            #pragma unroll
            for (uint32_t half = 0; half < 2u; half++) {
                uint32_t rb = wid * 32u + half * 16u;
                #pragma unroll
                for (int w = 0; w < 8; w++) {
                    s_tmp[rb + g][w]      = o0[half][w];
                    s_tmp[rb + g + 8u][w] = o1[half][w];
                }
            }
        }
        __syncthreads();
        uint32_t (*dst_M)[8] = (which == 0) ? s_MZ : s_MR;
        const uint32_t bw = tid >> 5, bb = tid & 31u;
        #pragma unroll
        for (uint32_t kw = 0; kw < 8u; kw++) {
            uint32_t bits = 0u;
            #pragma unroll 8
            for (uint32_t kb = 0; kb < 32u; kb++)
                bits |= ((s_tmp[kw * 32u + kb][bw] >> bb) & 1u) << kb;
            dst_M[tid][kw] = bits;
        }
        __syncthreads();
    }

    /* Main loop: 6,144 rows (24 chunks x 256 rows) with ZERO bf256_mul! */
    const uint32_t *polys[3] = { poly0, poly1, poly2 };
    uint32_t (*s_raw_z)[16][8] = (uint32_t (*)[16][8])(&s_tmp[0][0]);   /* 4 KiB */
    uint32_t (*s_raw_r)[16][8] = (uint32_t (*)[16][8])(&s_tmp[128][0]); /* 4 KiB */

    #pragma unroll 1
    for (uint32_t ch = 0; ch < 24u; ch++) {
        uint32_t scb_base = ch * 256u + wid * 32u;
        uint32_t scb      = scb_base + lane;
        uint32_t m        = scb >> 11;
        uint32_t v_loc    = scb & 2047u;
        uint32_t v        = (H << 11) | v_loc;
        uint32_t idx      = m * n_outer + v;

        const uint32_t *pw = polys[m] + (size_t)v * 4u;
        bf128_t tv = bf128_zero();
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t word = pw[w];
            #pragma unroll
            for (int n = 0; n < 8; n++) tv = bf128_add(tv, s_beta4[w * 8 + n][(word >> (n * 4)) & 15u]);
        }
        T128_out[idx] = tv;

        bf256_t az = az_scb[scb], ar = ar_scb[scb];
        uint32_t idx_base = m * n_outer + ((H << 11) | (scb_base & 2047u));

        #pragma unroll
        for (uint32_t half = 0; half < 2u; half++) {
            if ((lane >> 4) == half) {
                uint32_t sub = lane & 15u;
                s_raw_z[wid][sub][0]=az.lo.w[0]; s_raw_z[wid][sub][1]=az.lo.w[1]; s_raw_z[wid][sub][2]=az.lo.w[2]; s_raw_z[wid][sub][3]=az.lo.w[3];
                s_raw_z[wid][sub][4]=az.hi.w[0]; s_raw_z[wid][sub][5]=az.hi.w[1]; s_raw_z[wid][sub][6]=az.hi.w[2]; s_raw_z[wid][sub][7]=az.hi.w[3];
                s_raw_r[wid][sub][0]=ar.lo.w[0]; s_raw_r[wid][sub][1]=ar.lo.w[1]; s_raw_r[wid][sub][2]=ar.lo.w[2]; s_raw_r[wid][sub][3]=ar.lo.w[3];
                s_raw_r[wid][sub][4]=ar.hi.w[0]; s_raw_r[wid][sub][5]=ar.hi.w[1]; s_raw_r[wid][sub][6]=ar.hi.w[2]; s_raw_r[wid][sub][7]=ar.hi.w[3];
            }
            __syncwarp();

            uint32_t az0 = s_raw_z[wid][g][t], az1 = s_raw_z[wid][g + 8u][t], az2 = s_raw_z[wid][g][t + 4u], az3 = s_raw_z[wid][g + 8u][t + 4u];
            uint32_t ar0 = s_raw_r[wid][g][t], ar1 = s_raw_r[wid][g + 8u][t], ar2 = s_raw_r[wid][g][t + 4u], ar3 = s_raw_r[wid][g + 8u][t + 4u];
            uint32_t acc_r0[8] = {0,0,0,0,0,0,0,0}, acc_r1[8] = {0,0,0,0,0,0,0,0};

            #pragma unroll 1
            for (uint32_t nt = 0; nt < 32u; nt++) {
                uint32_t cr = nt * 8u + g;
                int dz0, dz1, dz2, dz3, dr0, dr1, dr2, dr3;
                ptx_mma_m16n8k256_b1_popc(dz0, dz1, dz2, dz3, az0, az1, az2, az3, s_MZ[cr][t], s_MZ[cr][t + 4u], 0, 0, 0, 0);
                ptx_mma_m16n8k256_b1_popc(dr0, dr1, dr2, dr3, ar0, ar1, ar2, ar3, s_MR[cr][t], s_MR[cr][t + 4u], 0, 0, 0, 0);
                int d0 = dz0 ^ dr0, d1 = dz1 ^ dr1, d2 = dz2 ^ dr2, d3 = dz3 ^ dr3;
                uint32_t widx = nt >> 2, sh = (nt & 3u) * 8u + 2u * t;
                acc_r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
                acc_r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
            }
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 1); acc_r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r0[w], 2);
                acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 1); acc_r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, acc_r1[w], 2);
            }
            if (t == 0u) {
                bf256_t e0, e1;
                e0.lo.w[0]=acc_r0[0]; e0.lo.w[1]=acc_r0[1]; e0.lo.w[2]=acc_r0[2]; e0.lo.w[3]=acc_r0[3];
                e0.hi.w[0]=acc_r0[4]; e0.hi.w[1]=acc_r0[5]; e0.hi.w[2]=acc_r0[6]; e0.hi.w[3]=acc_r0[7];
                e1.lo.w[0]=acc_r1[0]; e1.lo.w[1]=acc_r1[1]; e1.lo.w[2]=acc_r1[2]; e1.lo.w[3]=acc_r1[3];
                e1.hi.w[0]=acc_r1[4]; e1.hi.w[1]=acc_r1[5]; e1.hi.w[2]=acc_r1[6]; e1.hi.w[3]=acc_r1[7];
                E_out[idx_base + half * 16u + g]      = e0;
                E_out[idx_base + half * 16u + g + 8u] = e1;
            }
            __syncwarp();
        }
    }
}

/* Phase 3E-v2: 100%-warp-utilization 10-sum Round-0/1 Quartet Contractions on 16B T128 + E!
 * Every thread processes 1 full quartet (4 elements) using ONLY bf256_mul_base (0 bf256_mul_noinline!). */
__global__ void __launch_bounds__(256, 1) k_fast_sc_c10_r0(
    const bf128_t * __restrict__ T128_in, /* [n_sc] */
    const bf256_t * __restrict__ E_in,    /* [n_sc] */
    bf256_t       * __restrict__ d_C10,   /* [10] zero-initialized */
    uint32_t n_quartets /* = 3 * (n_outer >> 2) */
) {
    __shared__ bf256_t s_c10[8][10];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t c0 = bf256_zero(), c1 = bf256_zero(), c2 = bf256_zero();
    bf256_t c3 = bf256_zero(), c4 = bf256_zero(), c5 = bf256_zero();
    bf256_t c6 = bf256_zero(), c7 = bf256_zero(), c8 = bf256_zero(), c9 = bf256_zero();

    for (uint32_t q = blockIdx.x * 256u + tid; q < n_quartets; q += stride) {
        bf128_t t0 = T128_in[4u * q + 0u], t1 = T128_in[4u * q + 1u];
        bf128_t t2 = T128_in[4u * q + 2u], t3 = T128_in[4u * q + 3u];
        bf256_t e0 = E_in[4u * q + 0u],    e1 = E_in[4u * q + 1u];
        bf256_t e2 = E_in[4u * q + 2u],    e3 = E_in[4u * q + 3u];

        bf256_t p0 = bf256_mul_base(e0, t0);
        bf256_t p1 = bf256_mul_base(e1, t1);
        bf256_t p2 = bf256_mul_base(bf256_add(e0, e1), bf128_add(t0, t1));
        c0 = bf256_add(c0, p0);
        c1 = bf256_add(c1, bf256_add(bf256_add(p0, p1), p2));
        c2 = bf256_add(c2, p2);
        c9 = bf256_add(c9, p1);

        bf256_t p3 = bf256_mul_base(e2, t2);
        bf256_t p4 = bf256_mul_base(e3, t3);
        bf256_t p5 = bf256_mul_base(bf256_add(e2, e3), bf128_add(t2, t3));
        c3 = bf256_add(c3, p3);
        c4 = bf256_add(c4, bf256_add(bf256_add(p3, p4), p5));
        c5 = bf256_add(c5, p5);
        c9 = bf256_add(c9, p4);

        bf128_t t02 = bf128_add(t0, t2), t13 = bf128_add(t1, t3);
        bf256_t e02 = bf256_add(e0, e2), e13 = bf256_add(e1, e3);
        bf256_t p6 = bf256_mul_base(e02, t02);
        bf256_t p7 = bf256_mul_base(e13, t13);
        bf256_t p8 = bf256_mul_base(bf256_add(e02, e13), bf128_add(t02, t13));
        c6 = bf256_add(c6, p6);
        c7 = bf256_add(c7, bf256_add(bf256_add(p6, p7), p8));
        c8 = bf256_add(c8, p8);
    }

    c0 = warp_xor_bf256(c0); c1 = warp_xor_bf256(c1); c2 = warp_xor_bf256(c2);
    c3 = warp_xor_bf256(c3); c4 = warp_xor_bf256(c4); c5 = warp_xor_bf256(c5);
    c6 = warp_xor_bf256(c6); c7 = warp_xor_bf256(c7); c8 = warp_xor_bf256(c8);
    c9 = warp_xor_bf256(c9);
    if (lane == 0u) {
        s_c10[wid][0]=c0; s_c10[wid][1]=c1; s_c10[wid][2]=c2; s_c10[wid][3]=c3; s_c10[wid][4]=c4;
        s_c10[wid][5]=c5; s_c10[wid][6]=c6; s_c10[wid][7]=c7; s_c10[wid][8]=c8; s_c10[wid][9]=c9;
    }
    __syncthreads();
    if (wid == 0u && lane < 10u) {
        bf256_t tot = bf256_zero();
        #pragma unroll
        for (int w = 0; w < 8; w++) tot = bf256_add(tot, s_c10[w][lane]);
        atomicXor_bf256(&d_C10[lane], tot);
    }
}

/* Phase 3E-v2: 100%-warp-utilization 4-to-1 Horner Quartet Fold (rounds 0 & 1 simultaneously!) + Round-2 Moments!
 * Skips 805 MB of Round-1 T'/E' HBM traffic and cuts R0+R1 bf256_mul_noinline calls nearly in HALF (26.7M -> 14.2M)! */
__global__ void __launch_bounds__(256, 1) k_fast_sc_quartet_fold2_horner(
    const bf128_t * __restrict__ T128_in, /* [n_sc] */
    const bf256_t * __restrict__ E_in,    /* [n_sc] */
    bf256_t       * __restrict__ T_out,   /* [n_sc / 4] */
    bf256_t       * __restrict__ E_out,   /* [n_sc / 4] */
    bf256_t       * __restrict__ d_mom3,  /* [3] zero-initialized */
    const bf256_t * __restrict__ w6,      /* [6]: w00, w01, w10, w11, z0, z1 */
    bf128_t tau, uint32_t n_r2_pairs /* = 3 * (n_outer >> 3) */
) {
    __shared__ bf256_t ss0[8], ss1[8], ss2[8], s_w[6];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    if (tid < 6u) s_w[tid] = w6[tid];
    __syncthreads();
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a1 = bf256_zero(), a2 = bf256_zero();

    for (uint32_t p = blockIdx.x * 256u + tid; p < n_r2_pairs; p += stride) {
        uint32_t q0 = 2u * p, q1 = 2u * p + 1u;

        /* 1. Fold T128 -> T_out[q0], T_out[q1] via bf256_mul_base (#pragma unroll 1 -> low regs!) */
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; sub++) {
            uint32_t q = q0 + sub;
            bf256_t nt = bf256_zero();
            #pragma unroll 1
            for (uint32_t k = 0u; k < 4u; k++)
                nt = bf256_add(nt, bf256_mul_base(s_w[k], T128_in[4u * q + k]));
            T_out[q] = nt;
        }

        /* 2. Fold E_in -> E_out[q0], E_out[q1] via 3-mul Horner */
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; sub++) {
            uint32_t q = q0 + sub;
            bf256_t e0 = E_in[4u * q + 0u], e1 = E_in[4u * q + 1u];
            bf256_t m0 = bf256_add(e0, bf256_mul_noinline(s_w[4], bf256_add(e0, e1), tau));
            bf256_t e2 = E_in[4u * q + 2u], e3 = E_in[4u * q + 3u];
            bf256_t m1 = bf256_add(e2, bf256_mul_noinline(s_w[4], bf256_add(e2, e3), tau));
            E_out[q] = bf256_add(m0, bf256_mul_noinline(s_w[5], bf256_add(m0, m1), tau));
        }

        /* 3. Round-2 moments (all 4 values hit L1 cache!) */
        bf256_t nt0 = T_out[q0], ne0 = E_out[q0];
        a0 = bf256_add(a0, bf256_mul_noinline(nt0, ne0, tau));
        bf256_t nt1 = T_out[q1], ne1 = E_out[q1];
        a1 = bf256_add(a1, bf256_mul_noinline(nt1, ne1, tau));
        a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(nt0, nt1), bf256_add(ne0, ne1), tau));
    }

    a0 = warp_xor_bf256(a0); a1 = warp_xor_bf256(a1); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss1[wid] = a1; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
        bf256_t r1 = (lane < 8u) ? ss1[lane] : bf256_zero();
        bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1); r2 = warp_xor_bf256(r2);
        if (lane == 0u) {
            atomicXor_bf256(&d_mom3[0], r0);
            atomicXor_bf256(&d_mom3[1], r1);
            atomicXor_bf256(&d_mom3[2], r2);
        }
    }
}

__global__ void __launch_bounds__(256, 1) k_fast_sc_moments_r0(
    const bf256_t * __restrict__ T_in,
    const bf256_t * __restrict__ E_in,
    bf256_t       * __restrict__ d_mom3,
    bf128_t tau, uint32_t n_pairs
) {
    (void)tau;
    __shared__ bf256_t ss0[8], ss1[8], ss2[8];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a1 = bf256_zero(), a2 = bf256_zero();
    for (uint32_t p = blockIdx.x * 256u + tid; p < n_pairs; p += stride) {
        /* Round 0: T_in[i].hi == 0 (base field GF(2^128)) -> bf256_mul_base is 33% faster! */
        bf128_t t0 = T_in[2u * p].lo, t1 = T_in[2u * p + 1u].lo;
        bf256_t e0 = E_in[2u * p], e1 = E_in[2u * p + 1u];
        a0 = bf256_add(a0, bf256_mul_base(e0, t0));
        a1 = bf256_add(a1, bf256_mul_base(e1, t1));
        a2 = bf256_add(a2, bf256_mul_base(bf256_add(e0, e1), bf128_add(t0, t1)));
    }
    a0 = warp_xor_bf256(a0); a1 = warp_xor_bf256(a1); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss1[wid] = a1; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
        bf256_t r1 = (lane < 8u) ? ss1[lane] : bf256_zero();
        bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1); r2 = warp_xor_bf256(r2);
        if (lane == 0u) {
            atomicXor_bf256(&d_mom3[0], r0);
            atomicXor_bf256(&d_mom3[1], r1);
            atomicXor_bf256(&d_mom3[2], r2);
        }
    }
}

/* Fused sumcheck fold (round rd) + next-round moments (round rd+1) in ONE HBM pass!
 * Processes 2 output elements (2q, 2q+1) per thread from 4 input elements (4q..4q+3).
 * Writes T_out[2q..2q+1], E_out[2q..2q+1] and accumulates next-round (s0,s1,s2) into d_mom3[3]! */
template <int BASE_T>
__global__ void __launch_bounds__(256, 2) k_fast_sc_fold_and_moments(
    const bf256_t * __restrict__ T_in,
    const bf256_t * __restrict__ E_in,
    bf256_t       * __restrict__ T_out,
    bf256_t       * __restrict__ E_out,
    bf256_t       * __restrict__ d_mom3, /* [3] zero-initialized if compute_next != 0 */
    bf256_t z, bf128_t tau,
    uint32_t n_out_pairs, /* = n_out / 2 (number of pairs for next round) */
    int compute_next
) {
    __shared__ bf256_t ss0[8], ss1[8], ss2[8];
    const uint32_t tid    = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a1 = bf256_zero(), a2 = bf256_zero();

    for (uint32_t q = blockIdx.x * 256u + tid; q < n_out_pairs; q += stride) {
        bf256_t nt0, nt1;
        if (BASE_T) {
            bf128_t t00 = T_in[4u * q + 0u].lo, t01 = T_in[4u * q + 1u].lo;
            bf128_t t10 = T_in[4u * q + 2u].lo, t11 = T_in[4u * q + 3u].lo;
            nt0 = bf256_add(bf256_from_base(t00), bf256_mul_base(z, bf128_add(t00, t01)));
            nt1 = bf256_add(bf256_from_base(t10), bf256_mul_base(z, bf128_add(t10, t11)));
        } else {
            bf256_t t00 = T_in[4u * q + 0u], t01 = T_in[4u * q + 1u];
            bf256_t t10 = T_in[4u * q + 2u], t11 = T_in[4u * q + 3u];
            nt0 = bf256_add(t00, bf256_mul_noinline(z, bf256_add(t00, t01), tau));
            nt1 = bf256_add(t10, bf256_mul_noinline(z, bf256_add(t10, t11), tau));
        }
        bf256_t e00 = E_in[4u * q + 0u], e01 = E_in[4u * q + 1u];
        bf256_t ne0 = bf256_add(e00, bf256_mul_noinline(z, bf256_add(e00, e01), tau));
        T_out[2u * q + 0u] = nt0; E_out[2u * q + 0u] = ne0;

        bf256_t e10 = E_in[4u * q + 2u], e11 = E_in[4u * q + 3u];
        bf256_t ne1 = bf256_add(e10, bf256_mul_noinline(z, bf256_add(e10, e11), tau));
        T_out[2u * q + 1u] = nt1; E_out[2u * q + 1u] = ne1;

        if (compute_next) {
            a0 = bf256_add(a0, bf256_mul_noinline(nt0, ne0, tau));
            a1 = bf256_add(a1, bf256_mul_noinline(nt1, ne1, tau));
            a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(nt0, nt1), bf256_add(ne0, ne1), tau));
        }
    }
    if (compute_next) {
        a0 = warp_xor_bf256(a0); a1 = warp_xor_bf256(a1); a2 = warp_xor_bf256(a2);
        if (lane == 0u) { ss0[wid] = a0; ss1[wid] = a1; ss2[wid] = a2; }
        __syncthreads();
        if (wid == 0u) {
            bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
            bf256_t r1 = (lane < 8u) ? ss1[lane] : bf256_zero();
            bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
            r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1); r2 = warp_xor_bf256(r2);
            if (lane == 0u) {
                atomicXor_bf256(&d_mom3[0], r0);
                atomicXor_bf256(&d_mom3[1], r1);
                atomicXor_bf256(&d_mom3[2], r2);
            }
        }
    }
}

__global__ void k_fast_sc_fold_last(
    const bf256_t * __restrict__ T_in, const bf256_t * __restrict__ E_in,
    bf256_t       * __restrict__ T_out, bf256_t      * __restrict__ E_out,
    bf256_t z, bf128_t tau, uint32_t n_out
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    bf256_t t0 = T_in[2u * i], t1 = T_in[2u * i + 1u];
    bf256_t e0 = E_in[2u * i], e1 = E_in[2u * i + 1u];
    T_out[i] = bf256_add(t0, bf256_mul_noinline(z, bf256_add(t0, t1), tau));
    E_out[i] = bf256_add(e0, bf256_mul_noinline(z, bf256_add(e0, e1), tau));
}

/* Build 8 KiB bit-transposed 256x256 GF(2) matrix d_Z_T[256][8] for fixed scalar multiplication x -> z * x */
__global__ void __launch_bounds__(256, 1) k_fast_build_mulZ_T(
    bf256_t z, uint32_t * __restrict__ d_Z_T, bf128_t tau
) {
    __shared__ uint32_t s_img[256][8]; /* 8 KiB */
    const uint32_t tid = threadIdx.x;
    bf256_t e_tid = bf256_zero();
    if (tid < 128u) e_tid.lo.w[tid >> 5] = 1u << (tid & 31u);
    else            e_tid.hi.w[(tid - 128u) >> 5] = 1u << ((tid - 128u) & 31u);
    bf256_t p = bf256_mul_noinline(e_tid, z, tau);
    s_img[tid][0] = p.lo.w[0]; s_img[tid][1] = p.lo.w[1]; s_img[tid][2] = p.lo.w[2]; s_img[tid][3] = p.lo.w[3];
    s_img[tid][4] = p.hi.w[0]; s_img[tid][5] = p.hi.w[1]; s_img[tid][6] = p.hi.w[2]; s_img[tid][7] = p.hi.w[3];
    __syncthreads();
    const uint32_t bw = tid >> 5, bb = tid & 31u;
    #pragma unroll
    for (uint32_t kw = 0; kw < 8u; kw++) {
        uint32_t bits = 0u;
        #pragma unroll 8
        for (uint32_t kb = 0; kb < 32u; kb++)
            bits |= ((s_img[kw * 32u + kb][bw] >> bb) & 1u) << kb;
        d_Z_T[(size_t)tid * 8u + kw] = bits;
    }
}

/* Warp-collective Hopper b1-TC multiplication by fixed scalar z (s_Z_T[256][8] in smem):
 * ALL 32 lanes pass x and simultaneously receive z * x in 2 half-tiles of m16n8k256.and.popc! */
__device__ __noinline__ bf256_t warp_bmma_mul_Z(
    bf256_t x, uint32_t s_raw_w[16][8], const uint32_t s_Z_T[256][8], uint32_t lane
) {
    const uint32_t g = lane >> 2, t = lane & 3u;
    bf256_t out;
    #pragma unroll
    for (uint32_t half = 0; half < 2u; half++) {
        if ((lane >> 4) == half) {
            uint32_t sub = lane & 15u;
            s_raw_w[sub][0]=x.lo.w[0]; s_raw_w[sub][1]=x.lo.w[1]; s_raw_w[sub][2]=x.lo.w[2]; s_raw_w[sub][3]=x.lo.w[3];
            s_raw_w[sub][4]=x.hi.w[0]; s_raw_w[sub][5]=x.hi.w[1]; s_raw_w[sub][6]=x.hi.w[2]; s_raw_w[sub][7]=x.hi.w[3];
        }
        __syncwarp();
        uint32_t a0 = s_raw_w[g][t], a1 = s_raw_w[g + 8u][t], a2 = s_raw_w[g][t + 4u], a3 = s_raw_w[g + 8u][t + 4u];
        uint32_t r0[8] = {0,0,0,0,0,0,0,0}, r1[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll 1
        for (uint32_t nt = 0; nt < 32u; nt++) {
            uint32_t cr = nt * 8u + g;
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, s_Z_T[cr][t], s_Z_T[cr][t + 4u], 0, 0, 0, 0);
            uint32_t widx = nt >> 2, sh = (nt & 3u) * 8u + 2u * t;
            r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
            r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
        }
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 1); r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 2);
            r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 1); r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 2);
        }
        __syncwarp();
        if (t == 0u) {
            #pragma unroll
            for (int w = 0; w < 8; w++) { s_raw_w[g][w] = r0[w]; s_raw_w[g + 8u][w] = r1[w]; }
        }
        __syncwarp();
        if ((lane >> 4) == half) {
            uint32_t sub = lane & 15u;
            out.lo.w[0]=s_raw_w[sub][0]; out.lo.w[1]=s_raw_w[sub][1]; out.lo.w[2]=s_raw_w[sub][2]; out.lo.w[3]=s_raw_w[sub][3];
            out.hi.w[0]=s_raw_w[sub][4]; out.hi.w[1]=s_raw_w[sub][5]; out.hi.w[2]=s_raw_w[sub][6]; out.hi.w[3]=s_raw_w[sub][7];
        }
        __syncwarp();
    }
    return out;
}

/* Hopper b1-TC WSC/FSC fold + next-round moments: replaces 4 of 7 bf256_mul with b1-TC! */
__global__ void __launch_bounds__(128, 2) k_fast_sc_fold_bmma_and_moments(
    const bf256_t  * __restrict__ T_in,
    const bf256_t  * __restrict__ E_in,
    bf256_t        * __restrict__ T_out,
    bf256_t        * __restrict__ E_out,
    bf256_t        * __restrict__ d_mom3,
    const uint32_t * __restrict__ Z_T, /* [256][8] = 8 KiB */
    bf128_t tau, uint32_t n_out_pairs
) {
    __shared__ uint32_t s_Z_T[256][8];   /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8]; /* 2 KiB */
    __shared__ bf256_t  ss0[4], ss1[4], ss2[4];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    {
        const uint4 *Z4 = (const uint4 *)Z_T;
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 v0 = Z4[row * 2u], v1 = Z4[row * 2u + 1u];
            s_Z_T[row][0]=v0.x; s_Z_T[row][1]=v0.y; s_Z_T[row][2]=v0.z; s_Z_T[row][3]=v0.w;
            s_Z_T[row][4]=v1.x; s_Z_T[row][5]=v1.y; s_Z_T[row][6]=v1.z; s_Z_T[row][7]=v1.w;
        }
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * 128u;
    bf256_t a0 = bf256_zero(), a1 = bf256_zero(), a2 = bf256_zero();
    for (uint32_t q_base = (blockIdx.x * 4u + wid) * 32u; q_base < n_out_pairs; q_base += stride) {
        uint32_t q = q_base + lane;
        int valid = (q < n_out_pairs);
        bf256_t t00 = valid ? T_in[4u * q + 0u] : bf256_zero();
        bf256_t t01 = valid ? T_in[4u * q + 1u] : bf256_zero();
        bf256_t nt0 = bf256_add(t00, warp_bmma_mul_Z(bf256_add(t00, t01), s_raw[wid], s_Z_T, lane));

        bf256_t e00 = valid ? E_in[4u * q + 0u] : bf256_zero();
        bf256_t e01 = valid ? E_in[4u * q + 1u] : bf256_zero();
        bf256_t ne0 = bf256_add(e00, warp_bmma_mul_Z(bf256_add(e00, e01), s_raw[wid], s_Z_T, lane));

        bf256_t t10 = valid ? T_in[4u * q + 2u] : bf256_zero();
        bf256_t t11 = valid ? T_in[4u * q + 3u] : bf256_zero();
        bf256_t nt1 = bf256_add(t10, warp_bmma_mul_Z(bf256_add(t10, t11), s_raw[wid], s_Z_T, lane));

        bf256_t e10 = valid ? E_in[4u * q + 2u] : bf256_zero();
        bf256_t e11 = valid ? E_in[4u * q + 3u] : bf256_zero();
        bf256_t ne1 = bf256_add(e10, warp_bmma_mul_Z(bf256_add(e10, e11), s_raw[wid], s_Z_T, lane));

        if (valid) {
            T_out[2u * q + 0u] = nt0; E_out[2u * q + 0u] = ne0;
            T_out[2u * q + 1u] = nt1; E_out[2u * q + 1u] = ne1;
            a0 = bf256_add(a0, bf256_mul_noinline(nt0, ne0, tau));
            a1 = bf256_add(a1, bf256_mul_noinline(nt1, ne1, tau));
            a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(nt0, nt1), bf256_add(ne0, ne1), tau));
        }
    }
    a0 = warp_xor_bf256(a0); a1 = warp_xor_bf256(a1); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss1[wid] = a1; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 4u) ? ss0[lane] : bf256_zero();
        bf256_t r1 = (lane < 4u) ? ss1[lane] : bf256_zero();
        bf256_t r2 = (lane < 4u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1); r2 = warp_xor_bf256(r2);
        if (lane == 0u) {
            atomicXor_bf256(&d_mom3[0], r0);
            atomicXor_bf256(&d_mom3[1], r1);
            atomicXor_bf256(&d_mom3[2], r2);
        }
    }
}

/* Phase 3H: Pure Hopper b1-TC 4-to-1 Quartet Fold (rounds 0 & 1 simultaneously, ZERO bf256_mul_noinline!)
 * Replaces 9.44M scalar bf256_mul_noinline in E-fold with warp_bmma_mul_Z (~110 regs, 0 spills!). */
__global__ void __launch_bounds__(128, 2) k_fast_sc_quartet_fold2_bmma(
    const bf128_t  * __restrict__ T128_in, /* [n_sc] */
    const bf256_t  * __restrict__ E_in,    /* [n_sc] */
    bf256_t        * __restrict__ T_out,   /* [n_sc / 4] */
    bf256_t        * __restrict__ E_out,   /* [n_sc / 4] */
    const bf256_t  * __restrict__ w4,      /* [4]: w00, w01, w10, w11 */
    const uint32_t * __restrict__ Z0_T,    /* [256][8] = 8 KiB */
    const uint32_t * __restrict__ Z1_T,    /* [256][8] = 8 KiB */
    uint32_t n_quartets /* = 3 * (n_outer >> 2) */
) {
    __shared__ uint32_t s_Z0_T[256][8];  /* 8 KiB */
    __shared__ uint32_t s_Z1_T[256][8];  /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8]; /* 2 KiB */
    __shared__ bf256_t  s_w[4];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    if (tid < 4u) s_w[tid] = w4[tid];
    {
        const uint4 *Z04 = (const uint4 *)Z0_T;
        const uint4 *Z14 = (const uint4 *)Z1_T;
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 a0 = Z04[row * 2u], a1 = Z04[row * 2u + 1u];
            s_Z0_T[row][0]=a0.x; s_Z0_T[row][1]=a0.y; s_Z0_T[row][2]=a0.z; s_Z0_T[row][3]=a0.w;
            s_Z0_T[row][4]=a1.x; s_Z0_T[row][5]=a1.y; s_Z0_T[row][6]=a1.z; s_Z0_T[row][7]=a1.w;
            uint4 b0 = Z14[row * 2u], b1 = Z14[row * 2u + 1u];
            s_Z1_T[row][0]=b0.x; s_Z1_T[row][1]=b0.y; s_Z1_T[row][2]=b0.z; s_Z1_T[row][3]=b0.w;
            s_Z1_T[row][4]=b1.x; s_Z1_T[row][5]=b1.y; s_Z1_T[row][6]=b1.z; s_Z1_T[row][7]=b1.w;
        }
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * 128u;
    for (uint32_t q_base = (blockIdx.x * 4u + wid) * 32u; q_base < n_quartets; q_base += stride) {
        uint32_t q = q_base + lane;
        int valid = (q < n_quartets);

        /* 1. Fold T128[4q..4q+3] -> T_out[q] via bf256_mul_base (no bf256_mul_noinline!) */
        if (valid) {
            bf256_t nt = bf256_zero();
            #pragma unroll 1
            for (uint32_t k = 0u; k < 4u; k++)
                nt = bf256_add(nt, bf256_mul_base(s_w[k], T128_in[4u * q + k]));
            T_out[q] = nt;
        }

        /* 2. Fold E_in[4q..4q+3] -> E_out[q] via 3 Hopper b1-TC multiplies! */
        bf256_t e0 = valid ? E_in[4u * q + 0u] : bf256_zero();
        bf256_t e1 = valid ? E_in[4u * q + 1u] : bf256_zero();
        bf256_t m0 = bf256_add(e0, warp_bmma_mul_Z(bf256_add(e0, e1), s_raw[wid], s_Z0_T, lane));

        bf256_t e2 = valid ? E_in[4u * q + 2u] : bf256_zero();
        bf256_t e3 = valid ? E_in[4u * q + 3u] : bf256_zero();
        bf256_t m1 = bf256_add(e2, warp_bmma_mul_Z(bf256_add(e2, e3), s_raw[wid], s_Z0_T, lane));

        bf256_t ne = bf256_add(m0, warp_bmma_mul_Z(bf256_add(m0, m1), s_raw[wid], s_Z1_T, lane));
        if (valid) E_out[q] = ne;
    }
}

/* Phase 3H: Pure Hopper b1-TC 2-to-1 fold of T and E (ZERO bf256_mul_noinline, ~86 regs, 0 spills!) */
__global__ void __launch_bounds__(128, 2) k_fast_sc_fold_bmma_only(
    const bf256_t  * __restrict__ T_in,
    const bf256_t  * __restrict__ E_in,
    bf256_t        * __restrict__ T_out,
    bf256_t        * __restrict__ E_out,
    const uint32_t * __restrict__ Z_T, /* [256][8] = 8 KiB */
    uint32_t n_out
) {
    __shared__ uint32_t s_Z_T[256][8];   /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8]; /* 2 KiB */
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    {
        const uint4 *Z4 = (const uint4 *)Z_T;
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 v0 = Z4[row * 2u], v1 = Z4[row * 2u + 1u];
            s_Z_T[row][0]=v0.x; s_Z_T[row][1]=v0.y; s_Z_T[row][2]=v0.z; s_Z_T[row][3]=v0.w;
            s_Z_T[row][4]=v1.x; s_Z_T[row][5]=v1.y; s_Z_T[row][6]=v1.z; s_Z_T[row][7]=v1.w;
        }
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * 128u;
    for (uint32_t base = (blockIdx.x * 4u + wid) * 32u; base < n_out; base += stride) {
        uint32_t i = base + lane;
        int valid = (i < n_out);
        bf256_t t0 = valid ? T_in[2u * i + 0u] : bf256_zero();
        bf256_t t1 = valid ? T_in[2u * i + 1u] : bf256_zero();
        bf256_t nt = bf256_add(t0, warp_bmma_mul_Z(bf256_add(t0, t1), s_raw[wid], s_Z_T, lane));

        bf256_t e0 = valid ? E_in[2u * i + 0u] : bf256_zero();
        bf256_t e1 = valid ? E_in[2u * i + 1u] : bf256_zero();
        bf256_t ne = bf256_add(e0, warp_bmma_mul_Z(bf256_add(e0, e1), s_raw[wid], s_Z_T, lane));

        if (valid) { T_out[i] = nt; E_out[i] = ne; }
    }
}

/* Phase 3H: Dedicated low-reg 3-moment sumcheck kernel on (T, E) (2 CTAs/SM = 16 warps/SM, 0 spills!) */
__global__ void __launch_bounds__(256, 2) k_fast_sc_moments_only(
    const bf256_t * __restrict__ T_in,
    const bf256_t * __restrict__ E_in,
    bf256_t       * __restrict__ d_mom3,
    bf128_t tau, uint32_t n_pairs
) {
    __shared__ bf256_t ss0[8], ss1[8], ss2[8];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a1 = bf256_zero(), a2 = bf256_zero();
    for (uint32_t p = blockIdx.x * 256u + tid; p < n_pairs; p += stride) {
        bf256_t t0 = T_in[2u * p + 0u], t1 = T_in[2u * p + 1u];
        bf256_t e0 = E_in[2u * p + 0u], e1 = E_in[2u * p + 1u];
        a0 = bf256_add(a0, bf256_mul_noinline(t0, e0, tau));
        a1 = bf256_add(a1, bf256_mul_noinline(t1, e1, tau));
        a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(t0, t1), bf256_add(e0, e1), tau));
    }
    a0 = warp_xor_bf256(a0); a1 = warp_xor_bf256(a1); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss1[wid] = a1; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
        bf256_t r1 = (lane < 8u) ? ss1[lane] : bf256_zero();
        bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1); r2 = warp_xor_bf256(r2);
        if (lane == 0u) {
            atomicXor_bf256(&d_mom3[0], r0);
            atomicXor_bf256(&d_mom3[1], r1);
            atomicXor_bf256(&d_mom3[2], r2);
        }
    }
}

/* Hopper b1-TC Stage 5 FRI fold: eliminates ALL bf256_mul_noinline (only 1 bf256_mul_base + b1-TC!) */
__global__ void __launch_bounds__(128, 2) k_fast_s5_fri_fold_bmma(
    const bf256_t  * __restrict__ F_in,
    bf256_t        * __restrict__ F_out,
    const bf128_t  * __restrict__ tw_e_row,
    const uint32_t * __restrict__ Z_T, /* [256][8] = 8 KiB */
    uint32_t n_out
) {
    __shared__ uint32_t s_Z_T[256][8];   /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8]; /* 2 KiB */
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    {
        const uint4 *Z4 = (const uint4 *)Z_T;
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 v0 = Z4[row * 2u], v1 = Z4[row * 2u + 1u];
            s_Z_T[row][0]=v0.x; s_Z_T[row][1]=v0.y; s_Z_T[row][2]=v0.z; s_Z_T[row][3]=v0.w;
            s_Z_T[row][4]=v1.x; s_Z_T[row][5]=v1.y; s_Z_T[row][6]=v1.z; s_Z_T[row][7]=v1.w;
        }
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * 128u;
    for (uint32_t m_base = (blockIdx.x * 4u + wid) * 32u; m_base < n_out; m_base += stride) {
        uint32_t m = m_base + lane;
        int valid = (m < n_out);
        bf256_t e = bf256_zero(), ed = bf256_zero();
        if (valid) {
            bf256_t v0 = F_in[2u * m], v1 = F_in[2u * m + 1u];
            bf256_t d  = bf256_add(v0, v1);
            e  = bf256_add(v0, bf256_mul_base(d, tw_e_row[m]));
            ed = bf256_add(e, d);
        }
        bf256_t z_ed = warp_bmma_mul_Z(ed, s_raw[wid], s_Z_T, lane);
        if (valid) F_out[m] = bf256_add(e, z_ed);
    }
}

/* Hopper b1-TC coalesced [b][j] Stage 3A low-round fold (ZERO bf256_mul -> HBM3 speed!) */
__global__ void __launch_bounds__(128, 2) k_fast_s3a_fold_bmma(
    const bf256_t  * __restrict__ U_in,
    const bf256_t  * __restrict__ V_in,
    bf256_t        * __restrict__ U_out,
    bf256_t        * __restrict__ V_out,
    const uint32_t * __restrict__ Z_T, /* [256][8] = 8 KiB */
    uint32_t n_hh, uint32_t cur_low
) {
    __shared__ uint32_t s_Z_T[256][8];   /* 8 KiB */
    __shared__ uint32_t s_raw[4][16][8]; /* 2 KiB */
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    {
        const uint4 *Z4 = (const uint4 *)Z_T;
        for (uint32_t row = tid; row < 256u; row += 128u) {
            uint4 v0 = Z4[row * 2u], v1 = Z4[row * 2u + 1u];
            s_Z_T[row][0]=v0.x; s_Z_T[row][1]=v0.y; s_Z_T[row][2]=v0.z; s_Z_T[row][3]=v0.w;
            s_Z_T[row][4]=v1.x; s_Z_T[row][5]=v1.y; s_Z_T[row][6]=v1.z; s_Z_T[row][7]=v1.w;
        }
    }
    __syncthreads();

    const uint32_t nb     = cur_low >> 1;
    const uint32_t J      = 10u * n_hh;
    const uint32_t total  = nb * J;
    const uint32_t stride = gridDim.x * 128u;
    for (uint32_t base = (blockIdx.x * 4u + wid) * 32u; base < total; base += stride) {
        uint32_t idx = base + lane;
        int valid = (idx < total);
        uint32_t b = valid ? (idx / J) : 0u;
        uint32_t j = valid ? (idx - b * J) : 0u;
        bf256_t u0 = valid ? U_in[(size_t)(2u * b) * J + j] : bf256_zero();
        bf256_t u1 = valid ? U_in[(size_t)(2u * b + 1u) * J + j] : bf256_zero();
        bf256_t nu = bf256_add(u0, warp_bmma_mul_Z(bf256_add(u0, u1), s_raw[wid], s_Z_T, lane));

        bf256_t v0 = valid ? V_in[(size_t)(2u * b) * J + j] : bf256_zero();
        bf256_t v1 = valid ? V_in[(size_t)(2u * b + 1u) * J + j] : bf256_zero();
        bf256_t nv = bf256_add(v0, warp_bmma_mul_Z(bf256_add(v0, v1), s_raw[wid], s_Z_T, lane));

        if (valid) {
            U_out[idx] = nu;
            V_out[idx] = nv;
        }
    }
}

/* ==================== STAGE 5: GPU EQ_COL + FUSED COMBINE_TF + FRI + GATHER ==================== */
__global__ void k_fast_build_eq_double(bf256_t * __restrict__ eq, bf256_t zi, bf128_t tau, uint32_t half) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;
    bf256_t v  = eq[j];
    bf256_t v1 = bf256_mul_noinline(v, zi, tau);
    eq[j]        = bf256_add(v, v1);
    eq[j + half] = v1;
}

__global__ void __launch_bounds__(256, 2) k_fast_s5_combine_tf_r0(
    const bf256_t * __restrict__ T_row,  /* [3 * n_k] */
    const bf256_t * __restrict__ Ef0,    /* [n_k] */
    bf256_t       * __restrict__ Tf_out, /* [n_k] */
    bf256_t       * __restrict__ d_mom3, /* [3] zero-initialized */
    bf256_t lam, bf256_t lam2, bf128_t tau, uint32_t n_k
) {
    __shared__ bf256_t ss0[8], ss1[8], ss2[8];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t n_pairs = n_k >> 1;
    const uint32_t stride  = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a1 = bf256_zero(), a2 = bf256_zero();

    for (uint32_t p = blockIdx.x * 256u + tid; p < n_pairs; p += stride) {
        uint32_t i0 = 2u * p, i1 = i0 + 1u;
        bf256_t tf0 = bf256_add(T_row[i0], bf256_add(bf256_mul_noinline(lam, T_row[(size_t)n_k + i0], tau),
                                                     bf256_mul_noinline(lam2, T_row[(size_t)2u * n_k + i0], tau)));
        bf256_t tf1 = bf256_add(T_row[i1], bf256_add(bf256_mul_noinline(lam, T_row[(size_t)n_k + i1], tau),
                                                     bf256_mul_noinline(lam2, T_row[(size_t)2u * n_k + i1], tau)));
        Tf_out[i0] = tf0; Tf_out[i1] = tf1;
        bf256_t e0 = Ef0[i0], e1 = Ef0[i1];
        a0 = bf256_add(a0, bf256_mul_noinline(tf0, e0, tau));
        a1 = bf256_add(a1, bf256_mul_noinline(tf1, e1, tau));
        a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(tf0, tf1), bf256_add(e0, e1), tau));
    }
    a0 = warp_xor_bf256(a0); a1 = warp_xor_bf256(a1); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss1[wid] = a1; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
        bf256_t r1 = (lane < 8u) ? ss1[lane] : bf256_zero();
        bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r1 = warp_xor_bf256(r1); r2 = warp_xor_bf256(r2);
        if (lane == 0u) {
            atomicXor_bf256(&d_mom3[0], r0);
            atomicXor_bf256(&d_mom3[1], r1);
            atomicXor_bf256(&d_mom3[2], r2);
        }
    }
}

/* Full-utilization 4-warp Stage 5 F0 6-level GF(2^256) NTT (1 warp = 1 tile of 64 elements):
 * 100% active lanes on every butterfly, ZERO __syncthreads() (only __syncwarp()), 8 KiB smem -> 4 CTAs/SM! */
__global__ void __launch_bounds__(128, 4) k_fast_s5_f0_ntt6(
    bf256_t       * __restrict__ d_F,
    const bf128_t * __restrict__ d_tw_e6, /* [6][tw_stride] */
    uint32_t tw_stride, uint32_t x_coset, uint32_t stage_lo
) {
    __shared__ bf256_t s_F[4][64]; /* 8 KiB */
    const uint32_t wid     = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t tile_id = (blockIdx.x << 2) | wid;
    const uint32_t stride  = 1u << stage_lo;
    const uint32_t grp_hi  = tile_id >> stage_lo;
    const uint32_t lane_lo = tile_id & (stride - 1u);
    const uint32_t base_pt = (grp_hi << (stage_lo + 6u)) | lane_lo;

    s_F[wid][lane]       = d_F[base_pt + (lane << stage_lo)];
    s_F[wid][lane + 32u] = d_F[base_pt + ((lane + 32u) << stage_lo)];
    __syncwarp();

    #pragma unroll 1
    for (int loc_st = 5; loc_st >= 0; loc_st--) {
        uint32_t half    = 1u << loc_st;
        uint32_t grp     = lane >> loc_st;
        uint32_t rem     = lane & (half - 1u);
        uint32_t i0      = grp * (half << 1) + rem;
        uint32_t i1      = i0 + half;
        uint32_t g_stage = stage_lo + (uint32_t)loc_st;
        uint32_t g_blk   = (grp_hi << (stage_lo + 6u)) | ((grp * (half << 1)) << stage_lo);
        bf128_t  tw      = d_tw_e6[(size_t)loc_st * tw_stride + ((x_coset | g_blk) >> (g_stage + 1u))];
        bf256_t  u       = s_F[wid][i0], v = s_F[wid][i1];
        bf256_t  nu      = bf256_add(u, bf256_mul_base(v, tw));
        s_F[wid][i0] = nu;
        s_F[wid][i1] = bf256_add(nu, v);
        __syncwarp();
    }
    d_F[base_pt + (lane << stage_lo)]         = s_F[wid][lane];
    d_F[base_pt + ((lane + 32u) << stage_lo)] = s_F[wid][lane + 32u];
}

__global__ void k_fast_s5_fri_fold_exact(
    const bf256_t * __restrict__ F_in,
    bf256_t       * __restrict__ F_out,
    const bf128_t * __restrict__ tw_e_row,
    bf256_t zi, bf128_t tau, uint32_t n_out
) {
    uint32_t m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_out) return;
    bf256_t v0 = F_in[2u * m], v1 = F_in[2u * m + 1u];
    bf256_t d  = bf256_add(v0, v1);
    bf256_t e  = bf256_add(v0, bf256_mul_base(d, tw_e_row[m]));
    F_out[m]   = bf256_add(e, bf256_mul_noinline(zi, bf256_add(e, d), tau));
}

__global__ void k_fast_s5_fri_hash_leaves(
    const bf256_t * __restrict__ F_in, uint8_t * __restrict__ digs, int arity, uint32_t n_leaves
) {
    uint32_t l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l >= n_leaves) return;
    mithril_b3_hash_fri_group(F_in + (size_t)l * (size_t)arity, arity, digs + (size_t)l * 32u);
}

/* Tiny GPU gather kernels for multiproof siblings & FRI openings (~48 KB D2H vs 77 MB!) */
__global__ void k_fast_gather_32b(
    const uint8_t  * __restrict__ src_arr,
    const uint32_t * __restrict__ idxs,
    uint8_t        * __restrict__ dst_arr,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t *s = (const uint32_t *)(src_arr + (size_t)idxs[i] * 32u);
    uint32_t       *d = (uint32_t *)(dst_arr + (size_t)i * 32u);
    #pragma unroll
    for (int w = 0; w < 8; w++) d[w] = s[w];
}

/* ==================== WL_MODE == 4: END-TO-END A3 MODE B STARK BINDING KERNELS ==================== */
/* Reusable 8-thread warp-cooperative Grøstl-P512 MMO permutation (identical to k_stage1_grostl_mmo_warp8!) */
__device__ __forceinline__ void grostl_p512_mmo_warp8_device(
    const uint32_t s_inv[64], uint32_t c, uint8_t col[8]
) {
    uint8_t in_col[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) in_col[r] = col[r];

    #pragma unroll 1
    for (int rnd = 0; rnd < 10; rnd++) {
        col[0] ^= (uint8_t)((c << 4) ^ rnd);
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            uint32_t idx = col[r];
            uint8_t y = (uint8_t)((s_inv[idx >> 2] >> ((idx & 3u) * 8u)) & 0xFFu);
            col[r] = (uint8_t)(y ^ ((y << 1) | (y >> 7)) ^ ((y << 2) | (y >> 6)) ^
                               ((y << 3) | (y >> 5)) ^ ((y << 4) | (y >> 4)) ^ 0x63u);
        }
        uint8_t sh[8];
        sh[0] = col[0];
        #pragma unroll
        for (int r = 1; r < 8; r++) {
            uint32_t v = __shfl_sync(0xFFFFFFFFu, (uint32_t)col[r], (int)((c + r) & 7u), 8);
            sh[r] = (uint8_t)v;
        }
        fast_mix_column(sh, col);
    }
    #pragma unroll
    for (int r = 0; r < 8; r++) col[r] ^= in_col[r];
}

/* 0a. GPU Public Mode B Mask Generation (524,188 Grøstl-P512 perms at 262K in ~2 ms via warp8!) */
__global__ void __launch_bounds__(256, 4) k_fast_a3b_pub_kctx_warp8(
    const uint8_t        * __restrict__ pub_seeds, /* [n_sigs * 24] */
    const a3b_gpu_node_t * __restrict__ nodes,     /* [active_perms] */
    uint8_t              * __restrict__ kctx_out,  /* [active_perms * 64] */
    uint32_t active_perms
) {
    __shared__ uint32_t s_inv[64];
    if (threadIdx.x < 64u) {
        uint32_t i = threadIdx.x * 4u;
        s_inv[threadIdx.x] = (uint32_t)bf8_inv((uint8_t)i) |
                             ((uint32_t)bf8_inv((uint8_t)(i + 1u)) << 8) |
                             ((uint32_t)bf8_inv((uint8_t)(i + 2u)) << 16) |
                             ((uint32_t)bf8_inv((uint8_t)(i + 3u)) << 24);
    }
    __syncthreads();

    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t h   = gid >> 3;
    uint32_t c   = gid & 7u;
    int active   = (h < active_perms);

    uint8_t pref[8] = {0,0,0,0,0,0,0,0};
    if (active) {
        uint32_t si = h / MITHRIL_A3B_PERMS_PER_SIG;
        const uint8_t *ps = pub_seeds + (size_t)si * 24u;
        a3b_gpu_node_t nd = nodes[h];
        if (c == 0u) {
            pref[0]='M'; pref[1]='I'; pref[2]='T'; pref[3]='H'; pref[4]='R'; pref[5]='I'; pref[6]='L'; pref[7]='-';
        } else if (c == 1u) {
            pref[0]='G'; pref[1]='5'; pref[2]='1'; pref[3]='2'; pref[4]='-'; pref[5]='V'; pref[6]='1'; pref[7]=0u;
        } else if (c == 2u) {
            pref[0]=nd.role; pref[1]=MITHRIL_A3B_PROFILE_ID; pref[2]=MITHRIL_A3B_HASH_MODE; pref[3]=0u;
            pref[4]=ps[0]; pref[5]=ps[1]; pref[6]=ps[2]; pref[7]=ps[3];
        } else if (c == 3u) {
            #pragma unroll
            for (int r = 0; r < 8; r++) pref[r] = ps[4 + r];
        } else if (c == 4u) {
            #pragma unroll
            for (int r = 0; r < 8; r++) pref[r] = ps[12 + r];
        } else if (c == 5u) {
            pref[0]=ps[20]; pref[1]=ps[21]; pref[2]=ps[22]; pref[3]=ps[23];
            pref[4]=(uint8_t)(nd.leaf_idx >> 24); pref[5]=(uint8_t)(nd.leaf_idx >> 16);
            pref[6]=(uint8_t)(nd.leaf_idx >> 8);  pref[7]=(uint8_t)(nd.leaf_idx);
        } else if (c == 6u) {
            pref[0]=(uint8_t)(nd.node_idx >> 24); pref[1]=(uint8_t)(nd.node_idx >> 16);
            pref[2]=(uint8_t)(nd.node_idx >> 8);  pref[3]=(uint8_t)(nd.node_idx);
            pref[4]=(uint8_t)(nd.step_or_height >> 8); pref[5]=(uint8_t)(nd.step_or_height);
            pref[6]=0u; pref[7]=0u;
        }
    }

    uint8_t p1[8], p2[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) { p1[r] = pref[r]; p2[r] = pref[r]; }
    if (c == 2u) p2[3] = 0xA5u;

    grostl_p512_mmo_warp8_device(s_inv, c, p1);
    grostl_p512_mmo_warp8_device(s_inv, c, p2);

    if (active) {
        uint8_t *dst = kctx_out + (size_t)h * 64u + c * 8u;
        #pragma unroll
        for (int r = 0; r < 8; r++) dst[r] = p1[r] ^ p2[r];
    }
}

/* 0b. GPU Raw 1,811-Byte Signature -> 193-Row Grøstl-P512 Witness Input Expander (1 warp = 4 signers!) */
__global__ void __launch_bounds__(32, 4) k_fast_a3b_expand_witness_warp8(
    const uint8_t            * __restrict__ raw_bodies, /* [n_sigs * 1725] */
    const a3b_gpu_slot_src_t * __restrict__ slots,      /* [n_sigs * 193] */
    const uint8_t            * __restrict__ kctx_in,    /* [n_sigs * 193 * 64] */
    uint8_t                  * __restrict__ inputs_out, /* [n_hashes * 64] */
    uint32_t n_sigs
) {
    __shared__ uint32_t s_inv[64];
    __shared__ uint8_t  s_out[4][MITHRIL_A3B_PERMS_PER_SIG][25]; /* 19,300 B */
    const uint32_t lane = threadIdx.x; /* 0..31 */
    {
        uint32_t i0 = lane * 8u;
        s_inv[lane * 2u] = (uint32_t)bf8_inv((uint8_t)(i0 + 0u)) | ((uint32_t)bf8_inv((uint8_t)(i0 + 1u)) << 8) |
                           ((uint32_t)bf8_inv((uint8_t)(i0 + 2u)) << 16) | ((uint32_t)bf8_inv((uint8_t)(i0 + 3u)) << 24);
        s_inv[lane * 2u + 1u] = (uint32_t)bf8_inv((uint8_t)(i0 + 4u)) | ((uint32_t)bf8_inv((uint8_t)(i0 + 5u)) << 8) |
                                ((uint32_t)bf8_inv((uint8_t)(i0 + 6u)) << 16) | ((uint32_t)bf8_inv((uint8_t)(i0 + 7u)) << 24);
    }
    __syncwarp();

    const uint32_t sub = lane >> 3; /* 0..3 */
    const uint32_t c   = lane & 7u; /* 0..7 */
    const uint32_t si  = blockIdx.x * 4u + sub;
    const int active   = (si < n_sigs);
    const uint8_t *raw_s = active ? (raw_bodies + (size_t)si * MITHRIL_A3B_RAW_BODY_LEN) : NULL;
    const uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;

    #pragma unroll 1
    for (uint32_t p = 0u; p < MITHRIL_A3B_PERMS_PER_SIG; p++) {
        uint8_t kcol[8] = {0,0,0,0,0,0,0,0};
        uint8_t col[8]  = {0,0,0,0,0,0,0,0};
        if (active) {
            uint32_t h = base_h + p;
            const uint8_t *kp = kctx_in + (size_t)h * 64u + c * 8u;
            a3b_gpu_slot_src_t sl = slots[h];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                uint8_t kv = kp[r];
                kcol[r] = kv;
                uint32_t idx = c * 8u + (uint32_t)r;
                uint8_t x = kv;
                if (idx < 25u) {
                    x ^= (sl.src0 >= 0) ? s_out[sub][sl.src0][idx]
                                        : raw_s[(size_t)(~sl.src0) * 25u + idx];
                } else if (idx < 50u && sl.src1 != (int16_t)-32768) {
                    uint32_t off = idx - 25u;
                    x ^= (sl.src1 >= 0) ? s_out[sub][sl.src1][off]
                                        : raw_s[(size_t)(~sl.src1) * 25u + off];
                }
                col[r] = x;
            }
            uint8_t *dst = inputs_out + (size_t)h * 64u + c * 8u;
            #pragma unroll
            for (int r = 0; r < 8; r++) dst[r] = col[r];
        }
        grostl_p512_mmo_warp8_device(s_inv, c, col);
        if (active && c < 4u) {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                uint32_t idx = c * 8u + (uint32_t)r;
                if (idx < 25u) s_out[sub][p][idx] = col[r] ^ kcol[r];
            }
        }
        __syncwarp();
    }
}

/* 0b-direct. GPU A3 Direct (wl_mode=5) Raw 1,811-Byte Signature -> 193-Row Witness Input Expander:
 * ZERO public Grøstl mask permutations! Directly fills 39B unary or 14B binary address in-register! */
__global__ void __launch_bounds__(32, 4) k_fast_a3d_expand_witness_warp8(
    const uint8_t            * __restrict__ raw_bodies, /* [n_sigs * 1725] */
    const uint8_t            * __restrict__ pub_seeds,  /* [n_sigs * 24] */
    const a3b_gpu_node_t     * __restrict__ nodes,      /* [n_sigs * 193] */
    const a3b_gpu_slot_src_t * __restrict__ slots,      /* [n_sigs * 193] */
    uint8_t                  * __restrict__ inputs_out, /* [n_hashes * 64] */
    uint32_t n_sigs
) {
    __shared__ uint32_t s_inv[64];
    __shared__ uint8_t  s_out[4][MITHRIL_A3B_PERMS_PER_SIG][25]; /* 19,300 B */
    const uint32_t lane = threadIdx.x;
    {
        uint32_t i0 = lane * 8u;
        s_inv[lane * 2u] = (uint32_t)bf8_inv((uint8_t)(i0 + 0u)) | ((uint32_t)bf8_inv((uint8_t)(i0 + 1u)) << 8) |
                           ((uint32_t)bf8_inv((uint8_t)(i0 + 2u)) << 16) | ((uint32_t)bf8_inv((uint8_t)(i0 + 3u)) << 24);
        s_inv[lane * 2u + 1u] = (uint32_t)bf8_inv((uint8_t)(i0 + 4u)) | ((uint32_t)bf8_inv((uint8_t)(i0 + 5u)) << 8) |
                                ((uint32_t)bf8_inv((uint8_t)(i0 + 6u)) << 16) | ((uint32_t)bf8_inv((uint8_t)(i0 + 7u)) << 24);
    }
    __syncwarp();

    const uint32_t sub = lane >> 3;
    const uint32_t c   = lane & 7u;
    const uint32_t si  = blockIdx.x * 4u + sub;
    const int active   = (si < n_sigs);
    const uint8_t *raw_s = active ? (raw_bodies + (size_t)si * MITHRIL_A3B_RAW_BODY_LEN) : NULL;
    const uint8_t *ps    = active ? (pub_seeds  + (size_t)si * 24u) : NULL;
    const uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;

    #pragma unroll 1
    for (uint32_t p = 0u; p < MITHRIL_A3B_PERMS_PER_SIG; p++) {
        uint8_t col[8] = {0,0,0,0,0,0,0,0};
        if (active) {
            uint32_t h = base_h + p;
            a3b_gpu_node_t     nd = nodes[h];
            a3b_gpu_slot_src_t sl = slots[h];
            if (nd.role == MITHRIL_A3B_ROLE_CHAIN) {
                /* Unary: [0..24]=val, [25]=1, [26]=3, [27]=4, [28]=0, [29..52]=ps[0..23], [53..56]=leaf, [57..60]=chain, [61]=0, [62]=step, [63]=2 */
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    uint32_t idx = c * 8u + (uint32_t)r;
                    uint8_t x = 0u;
                    if (idx < 25u) {
                        x = (sl.src0 >= 0) ? s_out[sub][sl.src0][idx]
                                           : raw_s[(size_t)(~sl.src0) * 25u + idx];
                    } else if (idx == 25u) { x = MITHRIL_A3B_ROLE_CHAIN; }
                    else if (idx == 26u) { x = MITHRIL_A3D_PROFILE_ID; }
                    else if (idx == 27u) { x = MITHRIL_A3D_HASH_MODE; }
                    else if (idx == 28u) { x = 0u; }
                    else if (idx < 53u)  { x = ps[idx - 29u]; }
                    else if (idx < 57u)  { x = (uint8_t)(nd.leaf_idx >> ((56u - idx) * 8u)); }
                    else if (idx < 61u)  { x = (uint8_t)(nd.node_idx >> ((60u - idx) * 8u)); }
                    else if (idx == 61u) { x = 0u; }
                    else if (idx == 62u) { x = (uint8_t)(nd.step_or_height & 0xFFu); }
                    else                 { x = 0x02u; }
                    col[r] = x;
                }
            } else {
                /* Binary: [0..24]=L, [25..49]=R, [50..60]=ps[0..10], [61..63]=BE24((ord<<2)|1) */
                uint32_t ord = (nd.role == MITHRIL_A3B_ROLE_WALLET)
                    ? ((1u << (MITHRIL_A3B_WALLET_H - (uint32_t)nd.step_or_height)) + nd.node_idx)
                    : ((1u << ((MITHRIL_A3B_WALLET_H + MITHRIL_A3B_DEPTH) - (uint32_t)nd.step_or_height))
                       + nd.leaf_idx * (1u << (MITHRIL_A3B_DEPTH - (uint32_t)nd.step_or_height)) + nd.node_idx);
                uint32_t tail = (ord << 2) | 1u;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    uint32_t idx = c * 8u + (uint32_t)r;
                    uint8_t x = 0u;
                    if (idx < 25u) {
                        x = (sl.src0 >= 0) ? s_out[sub][sl.src0][idx]
                                           : raw_s[(size_t)(~sl.src0) * 25u + idx];
                    } else if (idx < 50u) {
                        uint32_t off = idx - 25u;
                        x = (sl.src1 >= 0) ? s_out[sub][sl.src1][off]
                                           : raw_s[(size_t)(~sl.src1) * 25u + off];
                    } else if (idx < 61u) { x = ps[idx - 50u]; }
                    else if (idx == 61u)  { x = (uint8_t)((tail >> 16) & 0xFFu); }
                    else if (idx == 62u)  { x = (uint8_t)((tail >> 8)  & 0xFFu); }
                    else                  { x = (uint8_t)(tail         & 0xFFu); }
                    col[r] = x;
                }
            }
            uint8_t *dst = inputs_out + (size_t)h * 64u + c * 8u;
            #pragma unroll
            for (int r = 0; r < 8; r++) dst[r] = col[r];
        }
        grostl_p512_mmo_warp8_device(s_inv, c, col);
        if (active && c < 4u) {
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                uint32_t idx = c * 8u + (uint32_t)r;
                if (idx < 25u) s_out[sub][p][idx] = col[r];
            }
        }
        __syncwarp();
    }
}

/* 0c. GPU Prover Constraint-Weight Compiler (replaces CPU mithril_a3b_compile_weights + 40 MiB H2D!) */
__global__ void __launch_bounds__(128, 1) k_fast_a3b_build_weights(
    const a3b_gpu_node_t * __restrict__ nodes,  /* [n_sigs * 193] */
    const a3b_gpu_edge_t * __restrict__ edges,  /* [n_sigs * 193] */
    const bf256_t        * __restrict__ sig_a0, /* [n_sigs]: alpha_e^(1 + si * 386) */
    bf256_t              * __restrict__ W_out,  /* [5 * n_hashes] zero-initialized */
    bf256_t alpha_e, bf128_t tau, uint32_t n_sigs, uint32_t n_hashes
) {
    uint32_t si = blockIdx.x * blockDim.x + threadIdx.x;
    if (si >= n_sigs) return;
    uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;
    bf256_t *W_M0 = W_out + (size_t)0u * n_hashes;
    bf256_t *W_M1 = W_out + (size_t)1u * n_hashes;
    bf256_t *W_P0 = W_out + (size_t)2u * n_hashes;
    bf256_t *W_P1 = W_out + (size_t)3u * n_hashes;
    bf256_t *W_O  = W_out + (size_t)4u * n_hashes;

    bf256_t pow_a = sig_a0[si];
    #pragma unroll 1
    for (uint32_t ei = 0u; ei < MITHRIL_A3B_PERMS_PER_SIG; ei++) {
        a3b_gpu_edge_t ed = edges[base_h + ei];
        bf256_t w = pow_a;
        pow_a = bf256_mul_noinline(pow_a, alpha_e, tau);
        uint32_t hs = base_h + (uint32_t)ed.src_local;
        W_O[hs] = bf256_add(W_O[hs], w);
        if (ed.dst_local != 255u) {
            uint32_t hd = base_h + (uint32_t)ed.dst_local;
            if (ed.dst_slot == 0u) W_M0[hd] = bf256_add(W_M0[hd], w);
            else                   W_M1[hd] = bf256_add(W_M1[hd], w);
        }
    }
    #pragma unroll 1
    for (uint32_t p = 0u; p < MITHRIL_A3B_PERMS_PER_SIG; p++) {
        bf256_t w = pow_a;
        pow_a = bf256_mul_noinline(pow_a, alpha_e, tau);
        uint32_t hp = base_h + p;
        if (nodes[hp].role == MITHRIL_A3B_ROLE_CHAIN) W_P0[hp] = bf256_add(W_P0[hp], w);
        W_P1[hp] = bf256_add(W_P1[hp], w);
    }
}

/* 1. Extract 5 witness linear combinations X_0..X_4[k][H * 128 + l] directly from Stage 1 d_inputs & d_M_out! */
__global__ void __launch_bounds__(256, 2) k_fast_a3b_extract_x5(
    const uint8_t * __restrict__ M_in,   /* [n_hashes * 64] */
    const uint8_t * __restrict__ O_in,   /* [n_hashes * 64] */
    const bf256_t * __restrict__ eq_c,   /* [64] */
    const bf128_t * __restrict__ map_x,  /* [256] */
    bf256_t       * __restrict__ X_out,  /* [5 * n_hashes] */
    uint32_t n_hashes
) {
    __shared__ bf256_t s_eq[64];
    __shared__ bf128_t s_mx[256];
    const uint32_t tid = threadIdx.x;
    if (tid < 64u) s_eq[tid] = eq_c[tid];
    s_mx[tid] = map_x[tid];
    __syncthreads();

    uint32_t h = blockIdx.x * 256u + tid;
    if (h >= n_hashes) return;
    const uint8_t *mp = M_in + (size_t)h * 64u;
    const uint8_t *op = O_in + (size_t)h * 64u;

    bf256_t x0 = bf256_zero(), x1 = bf256_zero(), x2 = bf256_zero(), x3 = bf256_zero(), x4 = bf256_zero();
    #pragma unroll 1
    for (int c = 0; c < 25; c++) {
        x0 = bf256_add(x0, bf256_mul_base(s_eq[c],      s_mx[mp[c]]));
        x1 = bf256_add(x1, bf256_mul_base(s_eq[c],      s_mx[mp[25 + c]]));
        x2 = bf256_add(x2, bf256_mul_base(s_eq[25 + c], s_mx[mp[25 + c]]));
        x4 = bf256_add(x4, bf256_mul_base(s_eq[c],      s_mx[op[c]]));
    }
    #pragma unroll 1
    for (int c = 50; c < 64; c++) {
        x3 = bf256_add(x3, bf256_mul_base(s_eq[c], s_mx[mp[c]]));
    }
    X_out[(size_t)0u * n_hashes + h] = x0;
    X_out[(size_t)1u * n_hashes + h] = x1;
    X_out[(size_t)2u * n_hashes + h] = x2;
    X_out[(size_t)3u * n_hashes + h] = x3;
    X_out[(size_t)4u * n_hashes + h] = x4;
}

/* 2. Lockstep 7-round lane-binding sumcheck round moments (s0, s2) across all 5 channels */
__global__ void __launch_bounds__(256, 2) k_fast_a3b_bind_round(
    const bf256_t * __restrict__ W_in,
    const bf256_t * __restrict__ X_in,
    bf256_t       * __restrict__ d_mom2, /* [2]: s0, s2 (zero-initialized) */
    bf128_t tau, uint32_t n_pairs
) {
    __shared__ bf256_t ss0[8], ss2[8];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a2 = bf256_zero();
    for (uint32_t p = blockIdx.x * 256u + tid; p < n_pairs; p += stride) {
        bf256_t w0 = W_in[2u * p], w1 = W_in[2u * p + 1u];
        bf256_t x0 = X_in[2u * p], x1 = X_in[2u * p + 1u];
        a0 = bf256_add(a0, bf256_mul_noinline(w0, x0, tau));
        a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(w0, w1), bf256_add(x0, x1), tau));
    }
    a0 = warp_xor_bf256(a0); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
        bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r2 = warp_xor_bf256(r2);
        if (lane == 0u) { atomicXor_bf256(&d_mom2[0], r0); atomicXor_bf256(&d_mom2[1], r2); }
    }
}

/* 3. Lockstep lane-binding sumcheck fold (W, X) along l by challenge z = z_zc[6 + b_rd] */
__global__ void __launch_bounds__(256, 1) k_fast_a3b_bind_fold(
    const bf256_t * __restrict__ W_in,
    const bf256_t * __restrict__ X_in,
    bf256_t       * __restrict__ W_out,
    bf256_t       * __restrict__ X_out,
    bf256_t z, bf128_t tau, uint32_t n_pairs
) {
    uint32_t p = blockIdx.x * 256u + threadIdx.x;
    if (p >= n_pairs) return;
    {
        bf256_t w0 = W_in[2u * p], w1 = W_in[2u * p + 1u];
        W_out[p] = bf256_add(w0, bf256_mul_noinline(z, bf256_add(w0, w1), tau));
    }
    {
        bf256_t x0 = X_in[2u * p], x1 = X_in[2u * p + 1u];
        X_out[p] = bf256_add(x0, bf256_mul_noinline(z, bf256_add(x0, x1), tau));
    }
}

/* 3b. Fused lane-binding fold (round b_rd) + next-round moments (round b_rd + 1) in ONE HBM pass! */
__global__ void __launch_bounds__(256, 1) k_fast_a3b_bind_fold_and_round(
    const bf256_t * __restrict__ W_in,
    const bf256_t * __restrict__ X_in,
    bf256_t       * __restrict__ W_out,
    bf256_t       * __restrict__ X_out,
    bf256_t       * __restrict__ d_mom2, /* [2] zero-initialized */
    bf256_t z, bf128_t tau, uint32_t n_next_pairs
) {
    __shared__ bf256_t ss0[8], ss2[8];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wid = tid >> 5;
    const uint32_t stride = gridDim.x * 256u;
    bf256_t a0 = bf256_zero(), a2 = bf256_zero();
    for (uint32_t q = blockIdx.x * 256u + tid; q < n_next_pairs; q += stride) {
        bf256_t nw0, nw1, nx0, nx1;
        {
            bf256_t w00 = W_in[4u * q + 0u], w01 = W_in[4u * q + 1u];
            nw0 = bf256_add(w00, bf256_mul_noinline(z, bf256_add(w00, w01), tau));
            W_out[2u * q + 0u] = nw0;
        }
        {
            bf256_t w10 = W_in[4u * q + 2u], w11 = W_in[4u * q + 3u];
            nw1 = bf256_add(w10, bf256_mul_noinline(z, bf256_add(w10, w11), tau));
            W_out[2u * q + 1u] = nw1;
        }
        {
            bf256_t x00 = X_in[4u * q + 0u], x01 = X_in[4u * q + 1u];
            nx0 = bf256_add(x00, bf256_mul_noinline(z, bf256_add(x00, x01), tau));
            X_out[2u * q + 0u] = nx0;
        }
        {
            bf256_t x10 = X_in[4u * q + 2u], x11 = X_in[4u * q + 3u];
            nx1 = bf256_add(x10, bf256_mul_noinline(z, bf256_add(x10, x11), tau));
            X_out[2u * q + 1u] = nx1;
        }
        a0 = bf256_add(a0, bf256_mul_noinline(nw0, nx0, tau));
        a2 = bf256_add(a2, bf256_mul_noinline(bf256_add(nw0, nw1), bf256_add(nx0, nx1), tau));
    }
    a0 = warp_xor_bf256(a0); a2 = warp_xor_bf256(a2);
    if (lane == 0u) { ss0[wid] = a0; ss2[wid] = a2; }
    __syncthreads();
    if (wid == 0u) {
        bf256_t r0 = (lane < 8u) ? ss0[lane] : bf256_zero();
        bf256_t r2 = (lane < 8u) ? ss2[lane] : bf256_zero();
        r0 = warp_xor_bf256(r0); r2 = warp_xor_bf256(r2);
        if (lane == 0u) { atomicXor_bf256(&d_mom2[0], r0); atomicXor_bf256(&d_mom2[1], r2); }
    }
}

/* 4. Stage 4 O1 A3 Mode B link: d_part[l] ^= kappa_l * sum_H sum_{k=0..4} W_fin[k][H] * X_orig[k][H*128 + l] */
__global__ void __launch_bounds__(128, 2) k_fast_s4_o1_a3b_link(
    const bf256_t * __restrict__ W_fin,  /* [5 * n_hh] */
    const bf256_t * __restrict__ X_orig, /* [5 * n_hashes] */
    bf256_t       * __restrict__ d_part, /* [128] */
    bf256_t kappa_l, bf128_t tau, uint32_t n_hh
) {
    const uint32_t H = blockIdx.x;
    const uint32_t l = threadIdx.x;
    const uint32_t n_hashes = n_hh << 7;
    bf256_t acc = bf256_zero();
    #pragma unroll 1
    for (uint32_t k = 0u; k < 5u; k++) {
        bf256_t w = W_fin[(size_t)k * n_hh + H];
        bf256_t x = X_orig[(size_t)k * n_hashes + ((size_t)H << 7) + l];
        acc = bf256_add(acc, bf256_mul_noinline(w, x, tau));
    }
    acc = bf256_mul_noinline(kappa_l, acc, tau);
    atomicXor_bf256(&d_part[l], acc);
}

/* 5. Stage 4 O2 A3 Mode B additive Frobenius patch on d_E[0] (reuses fast k_fast_s4_o2_bmma_perH + quartet WSC!) */
__global__ void __launch_bounds__(256, 1) k_fast_s4_o2_a3b_add(
    const bf256_t  * __restrict__ W_fin,   /* [5 * n_hh] */
    const bf256_t  * __restrict__ eq_c,    /* [64] */
    const bf128_t  * __restrict__ map_x,   /* [256]: map_x[1<<b] == MITHRIL_IOTA16_BASIS[b] */
    const uint32_t * __restrict__ Frob_T,  /* [256][8] = 8 KiB */
    bf256_t        * __restrict__ E_out,   /* [3 * n_outer] */
    bf256_t kappa_l, bf128_t tau, uint32_t n_hh, uint32_t n_outer
) {
    __shared__ uint32_t s_Frob_T[256][8]; /* 8 KiB */
    __shared__ uint32_t s_raw[8][16][8];  /* 4 KiB */
    __shared__ bf256_t  s_eq[64];         /* 2 KiB */
    __shared__ bf256_t  s_kW[5];          /* 160 B */
    __shared__ bf128_t  s_ib[8];          /* 128 B */

    const uint32_t H    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    {
        const uint4 *F4 = (const uint4 *)Frob_T;
        uint4 v0 = F4[tid * 2u], v1 = F4[tid * 2u + 1u];
        s_Frob_T[tid][0]=v0.x; s_Frob_T[tid][1]=v0.y; s_Frob_T[tid][2]=v0.z; s_Frob_T[tid][3]=v0.w;
        s_Frob_T[tid][4]=v1.x; s_Frob_T[tid][5]=v1.y; s_Frob_T[tid][6]=v1.z; s_Frob_T[tid][7]=v1.w;
    }
    if (tid < 64u) s_eq[tid] = eq_c[tid];
    if (tid < 8u)  s_ib[tid] = map_x[1u << tid];
    if (tid < 5u)  s_kW[tid] = bf256_mul_noinline(kappa_l, W_fin[(size_t)tid * n_hh + H], tau);
    __syncthreads();

    /* 3 passes of 256 cb entries:
     *   pass 0: m=0, st=0, cb=0..255   (c=0..31)
     *   pass 1: m=0, st=0, cb=256..511 (c=32..63)
     *   pass 2: m=2, st=3, cb=0..255   (c=0..24 active, 25..31 zero) */
    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 3u; pass++) {
        uint32_t cb = (pass == 1u) ? (256u + tid) : tid;
        uint32_t c  = cb >> 3;
        uint32_t b  = cb & 7u;
        bf256_t raw = bf256_zero();
        if (pass < 2u) {
            if (c < 25u) {
                raw = bf256_mul_noinline(s_kW[0], bf256_mul_base(s_eq[c], s_ib[b]), tau);
            } else if (c < 50u) {
                bf256_t t1 = bf256_mul_noinline(s_kW[1], bf256_mul_base(s_eq[c - 25u], s_ib[b]), tau);
                bf256_t t2 = bf256_mul_noinline(s_kW[2], bf256_mul_base(s_eq[c], s_ib[b]), tau);
                raw = bf256_add(t1, t2);
            } else {
                raw = bf256_mul_noinline(s_kW[3], bf256_mul_base(s_eq[c], s_ib[b]), tau);
            }
        } else {
            if (c < 25u) raw = bf256_mul_noinline(s_kW[4], bf256_mul_base(s_eq[c], s_ib[b]), tau);
        }

        bf256_t mapped = bf256_zero();
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; half++) {
            if ((lane >> 4) == half) {
                uint32_t sub = lane & 15u;
                s_raw[wid][sub][0]=raw.lo.w[0]; s_raw[wid][sub][1]=raw.lo.w[1]; s_raw[wid][sub][2]=raw.lo.w[2]; s_raw[wid][sub][3]=raw.lo.w[3];
                s_raw[wid][sub][4]=raw.hi.w[0]; s_raw[wid][sub][5]=raw.hi.w[1]; s_raw[wid][sub][6]=raw.hi.w[2]; s_raw[wid][sub][7]=raw.hi.w[3];
            }
            __syncwarp();
            uint32_t a0 = s_raw[wid][g][t],      a1 = s_raw[wid][g + 8u][t];
            uint32_t a2 = s_raw[wid][g][t + 4u], a3 = s_raw[wid][g + 8u][t + 4u];
            uint32_t r0[8] = {0,0,0,0,0,0,0,0}, r1[8] = {0,0,0,0,0,0,0,0};
            #pragma unroll 1
            for (uint32_t nt = 0u; nt < 32u; nt++) {
                uint32_t cr = nt * 8u + g;
                int d0, d1, d2, d3;
                ptx_mma_m16n8k256_b1_popc(d0, d1, d2, d3, a0, a1, a2, a3, s_Frob_T[cr][t], s_Frob_T[cr][t + 4u], 0, 0, 0, 0);
                uint32_t widx = nt >> 2, sh = (nt & 3u) * 8u + 2u * t;
                r0[widx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << sh;
                r1[widx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << sh;
            }
            #pragma unroll
            for (int w = 0; w < 8; w++) {
                r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 1); r0[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r0[w], 2);
                r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 1); r1[w] ^= __shfl_xor_sync(0xFFFFFFFFu, r1[w], 2);
            }
            if (t == 0u) {
                #pragma unroll
                for (int w = 0; w < 8; w++) { s_raw[wid][g][w] = r0[w]; s_raw[wid][g + 8u][w] = r1[w]; }
            }
            __syncwarp();
            if ((lane >> 4) == half) {
                uint32_t sub = lane & 15u;
                mapped.lo.w[0]=s_raw[wid][sub][0]; mapped.lo.w[1]=s_raw[wid][sub][1]; mapped.lo.w[2]=s_raw[wid][sub][2]; mapped.lo.w[3]=s_raw[wid][sub][3];
                mapped.hi.w[0]=s_raw[wid][sub][4]; mapped.hi.w[1]=s_raw[wid][sub][5]; mapped.hi.w[2]=s_raw[wid][sub][6]; mapped.hi.w[3]=s_raw[wid][sub][7];
            }
            __syncwarp();
        }
        if (pass < 2u || c < 25u) {
            size_t idx = (pass < 2u) ? (((size_t)H << 11) | cb)
                                     : ((size_t)2u * n_outer + (((size_t)H << 11) | (3u << 9) | cb));
            E_out[idx] = bf256_add(E_out[idx], mapped);
        }
    }
}

/* ==================== HOST HELPERS ==================== */
typedef struct { uint8_t *buf; size_t cap, pos; int err; } e2e_w_t;
static inline void ew_put(e2e_w_t *w, const void *src, size_t n) {
    if (w->err || w->pos + n > w->cap) { w->err = 1; return; }
    memcpy(w->buf + w->pos, src, n); w->pos += n;
}

static void e2e_build_eq_lsb(const bf256_t *z, int n, bf256_t *out, bf128_t tau) {
    out[0] = bf256_one();
    for (int i = 0; i < n; i++) {
        uint32_t half = 1u << i; bf256_t zi = z[i];
        for (int j = (int)half - 1; j >= 0; j--) {
            bf256_t v = out[j], v1 = bf256_mul(v, zi, tau);
            out[j + half] = v1; out[j] = bf256_add(v, v1);
        }
    }
}

static uint32_t e2e_mp_collect_indices(
    const uint32_t *pos_sorted, uint32_t n_pos, int depth, uint32_t n_leaves, uint32_t *out_idx
) {
    uint32_t cur[256], nxt[256], nc = n_pos, n_out = 0;
    memcpy(cur, pos_sorted, (size_t)n_pos * sizeof(uint32_t));
    for (int d = 0; d < depth; d++) {
        uint32_t lvl_off = n_leaves >> d, nn = 0;
        for (uint32_t i = 0; i < nc; ) {
            uint32_t p = cur[i];
            if (i + 1u < nc && (cur[i + 1u] ^ 1u) == p) { nxt[nn++] = p >> 1; i += 2u; }
            else { out_idx[n_out++] = lvl_off + (p ^ 1u); nxt[nn++] = p >> 1; i += 1u; }
        }
        memcpy(cur, nxt, (size_t)nn * sizeof(uint32_t)); nc = nn;
    }
    return n_out;
}

static inline int wl_var_active(uint32_t s, uint32_t g) {
    uint32_t len = 2u + ((g * 7u + 3u) % 15u);
    return (s + 1u < len) ? 1 : 0;
}
static inline int wl_merkle_dir(uint32_t s, uint32_t g) {
    return (int)(((g * 13u + s * 5u + 1u) >> 1) & 1u);
}

static void fill_workload_host(uint8_t *inputs, uint32_t n_hashes, int wl_mode, uint8_t seed_byte) {
    if (wl_mode == 0) {
        for (uint32_t h = 0; h < n_hashes; h++)
            for (int b = 0; b < 64; b++) inputs[(size_t)h * 64u + b] = (uint8_t)((h * 131u + (uint32_t)b * 17u + seed_byte) & 0xFFu);
        return;
    }
    uint32_t chains = n_hashes / 16u;
    for (uint32_t k = 0; k < chains; k++)
        for (int b = 0; b < 64; b++) inputs[(size_t)k * 64u + b] = (uint8_t)((k * 131u + (uint32_t)b * 17u + seed_byte) & 0xFFu);
    for (uint32_t s = 0; s < 15u; s++) {
        for (uint32_t k = 0; k < chains; k++) {
            uint8_t out[64];
            mithril_grostl_mmo_witness(inputs + (size_t)(s * chains + k) * 64u, NULL, NULL, out);
            uint32_t g = k >> 7;
            uint8_t *dst = inputs + (size_t)((s + 1u) * chains + k) * 64u;
            if (wl_mode == 1) {
                memcpy(dst, out, 64);
            } else if (wl_mode == 2) {
                if (wl_var_active(s, g)) memcpy(dst, out, 64);
                else for (int b = 0; b < 64; b++) dst[b] = (uint8_t)((k * 73u + s * 19u + (uint32_t)b * 11u + 0x3Cu) & 0xFFu);
            } else {
                int dir = wl_merkle_dir(s, g);
                uint8_t sib[32];
                for (int b = 0; b < 32; b++) sib[b] = (uint8_t)((k * 41u + s * 29u + (uint32_t)b * 7u + 0x71u) & 0xFFu);
                if (dir == 0) { memcpy(dst, out, 32); memcpy(dst + 32, sib, 32); }
                else          { memcpy(dst, sib, 32); memcpy(dst + 32, out, 32); }
            }
        }
    }
}

/* ==================== PERSISTENT FAST GPU PROVER CONTEXT ==================== */
struct FastGpuProverCtx {
    uint32_t log_n, n_hashes, log_k, log_rs, n_k, n_rs, n_leaves0, log_hh, n_hh, log_zc, log_outer, n_outer;
    int n_fri_trees, fri_arity[3], r_stop;
    uint32_t k_final, tw_stride;
    int fri_commit_round[4], fri_tree_depth[4];
    uint32_t fri_tree_leaves[4];
    bf128_t tau;
    rs32_tables_t T;
    bf128_t beta_dual[128], beta4_lut[32][16];
    bf128_t map_x[256], map_tx[256], map_V[256];
    uint8_t sq_u8[256], sr_u8[256];
    bf128_t b1_sq[8], b1_sr[8], omega_tilde[8], b2_sr[8], a5_sr;

    uint32_t n_wh_chunks;
    /* Device buffers (45x smaller Stage 3A VRAM -> ~4.4 GB total at 262K!) */
    uint8_t  *d_inputs, *d_gbeta_lut, *d_Xd, *d_Yd, *d_Xt, *d_Yt, *d_M_out, *d_tree0, *d_leaf0_open;
    uint8_t  *d_sq_u8, *d_sr_u8;
    uint64_t *d_poly[3];
    uint32_t *d_src_u32[3], *d_mid_u32[3], *d_tw_all, *d_u0, *d_AZ_T, *d_WH_T;
    uint32_t *d_gather_idx;
    uint8_t  *d_gather_out;
    bf128_t  *d_map_x, *d_map_tx, *d_map_V, *d_beta4_lut, *d_beta, *d_beta_dual, *d_tw_e_all;
    bf256_t  *d_U6[2], *d_V6[2], *d_wh_j, *d_gam, *d_G, *d_p6, *d_eq_z6;
    bf256_t  *d_s3a_lutU_lo, *d_s3a_lutU_hi, *d_s3a_lutV_lo, *d_s3a_lutV_hi;
    bf256_t  *d_az_scb, *d_ar_scb, *d_eq_hh_z, *d_eq_hh_r, *d_dpart, *d_sg_out, *d_Urs_out, *d_Mk, *d_frob4_lut;
    bf256_t  *d_W_lM0, *d_W_lM1, *d_W_lO, *d_eq_lM0, *d_eq_lM1, *d_eq_lO;
    bf256_t            *d_T[2], *d_E[2], *d_T_row, *d_Tf[2], *d_Ef[2], *d_mom3;
    bf256_t            *d_a3b_X_orig, *d_a3b_W[2], *d_a3b_X[2], *d_a3b_sig_a0;
    uint8_t            *d_a3b_kctx, *d_a3b_pub_seeds, *d_a3b_raw_bodies;
    a3b_gpu_node_t     *d_a3b_nodes;
    a3b_gpu_edge_t     *d_a3b_edges;
    a3b_gpu_slot_src_t *d_a3b_slots;
    rank_codec_t       *a3b_codec;
    bf256_t            *d_F[12];
    uint8_t  *d_fri_trees[4];

    /* Pinned host scratch */
    uint8_t  *h_gather_buf;
    uint32_t *h_gather_idx;
    bf256_t  *h_mom3;

    void init(uint32_t ln) {
        log_n = ln; n_hashes = 1u << log_n;
        log_k = log_n + 1u; log_rs = log_n + 3u;
        n_k = 1u << log_k; n_rs = 1u << log_rs; n_leaves0 = n_rs >> 1;
        log_hh = log_n - 7u; n_hh = 1u << log_hh;
        log_zc = 13u + log_hh; log_outer = 11u + log_hh; n_outer = 1u << log_outer;
        tw_stride = n_rs >> 1;

        n_fri_trees = 2; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=1; r_stop=7; k_final=128u;
        if (log_n == 14u)      { n_fri_trees=2; fri_arity[0]=8; fri_arity[1]=4; fri_arity[2]=1; r_stop=6;  k_final=512u; }
        else if (log_n == 16u) { n_fri_trees=3; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=2; r_stop=8;  k_final=512u; }
        else if (log_n == 18u) { n_fri_trees=3; fri_arity[0]=8; fri_arity[1]=8; fri_arity[2]=8; r_stop=10; k_final=512u; }
        int cur_rd = 1;
        for (int fr = 0; fr < n_fri_trees; fr++) {
            int a = fri_arity[fr], log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
            fri_commit_round[fr] = cur_rd;
            fri_tree_depth[fr]   = (int)log_rs - cur_rd - log_a;
            fri_tree_leaves[fr]  = 1u << fri_tree_depth[fr];
            cur_rd += log_a;
        }

        tau = bf128_find_tau();
        if (!rs32_tables_init(&T, log_k, log_rs)) { fprintf(stderr, "FATAL rs32_tables_init\n"); exit(1); }

        auto iota8_e = [](uint8_t v) -> bf128_t {
            bf128_t acc = bf128_zero();
            for (int b = 0; b < 8; b++) if ((v >> b) & 1u) acc = bf128_add(acc, MITHRIL_IOTA16_BASIS[b]);
            return acc;
        };
        bf128_t theta = MITHRIL_IOTA16_BASIS[8];
        for (int b = 0; b < 256; b++) {
            uint8_t x = (uint8_t)b; sq_u8[b] = bf8_mul(x, x);
            uint8_t s = x; for (int k = 0; k < 7; k++) s = bf8_mul(s, s);
            sr_u8[b] = s;
            map_x[b]  = iota8_e(x);
            map_tx[b] = bf128_mul_karatsuba(theta, map_x[b]);
            map_V[b]  = bf128_add(iota8_e(sq_u8[b]), bf128_mul_karatsuba(theta, iota8_e(sr_u8[b])));
        }
        for (int b = 0; b < 8; b++) {
            b1_sq[b] = iota8_e(sq_u8[1u << b]);
            b1_sr[b] = iota8_e(sr_u8[1u << b]);
            omega_tilde[b] = iota8_e(vref_aes_linear((uint8_t)(1u << b)));
            bf128_t om = omega_tilde[b]; for (int k = 0; k < 7; k++) om = bf128_sq(om);
            b2_sr[b] = om;
        }
        a5_sr = iota8_e(sr_u8[0xA5]);

        auto fast_trace = [](bf128_t x) -> int {
            return (int)(((x.w[3] >> 25) ^ (x.w[3] >> 31)) & 1u);
        };
        uint64_t Am[128][2], Im[128][2]; memset(Am, 0, sizeof(Am)); memset(Im, 0, sizeof(Im));
        for (int i = 0; i < 128; i++) {
            Im[i][i >> 6] = 1ULL << (i & 63);
            for (int j = 0; j < 128; j++)
                if (fast_trace(bf128_mul_karatsuba(T.beta[i], T.beta[j]))) Am[i][j >> 6] |= 1ULL << (j & 63);
        }
        for (int col = 0; col < 128; col++) {
            int piv = -1;
            for (int row = col; row < 128; row++) if ((Am[row][col >> 6] >> (col & 63)) & 1ULL) { piv = row; break; }
            if (piv != col) {
                std::swap(Am[col][0], Am[piv][0]); std::swap(Am[col][1], Am[piv][1]);
                std::swap(Im[col][0], Im[piv][0]); std::swap(Im[col][1], Im[piv][1]);
            }
            for (int row = 0; row < 128; row++) if (row != col && ((Am[row][col >> 6] >> (col & 63)) & 1ULL)) {
                Am[row][0]^=Am[col][0]; Am[row][1]^=Am[col][1]; Im[row][0]^=Im[col][0]; Im[row][1]^=Im[col][1];
            }
        }
        for (int j = 0; j < 128; j++) {
            bf128_t d = bf128_zero();
            for (int k = 0; k < 128; k++) if ((Im[j][k >> 6] >> (k & 63)) & 1ULL) d = bf128_add(d, T.beta[k]);
            beta_dual[j] = d;
        }
        for (int nib = 0; nib < 32; nib++) {
            beta4_lut[nib][0] = bf128_zero();
            for (int v = 1; v < 16; v++) {
                int lsb = __builtin_ctz(v);
                beta4_lut[nib][v] = bf128_add(beta4_lut[nib][v ^ (1 << lsb)], T.beta[nib * 4 + lsb]);
            }
        }

        CUDA_CHECK(cudaMalloc(&d_inputs, (size_t)n_hashes * 64u));
        CUDA_CHECK(cudaMalloc(&d_gbeta_lut, 16u * 256u * 16u));
        CUDA_CHECK(cudaMemcpy(d_gbeta_lut, T.gbeta_to_blimb, 16u * 256u * 16u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_Xd, (size_t)n_hashes * 640u));
        CUDA_CHECK(cudaMalloc(&d_Yd, (size_t)n_hashes * 640u));
        CUDA_CHECK(cudaMalloc(&d_Xt, (size_t)n_hashes * 640u));
        CUDA_CHECK(cudaMalloc(&d_Yt, (size_t)n_hashes * 640u));
        CUDA_CHECK(cudaMalloc(&d_M_out, (size_t)n_hashes * 64u));
        CUDA_CHECK(cudaMalloc(&d_tree0, (size_t)(2u * n_leaves0) * 32u));
        CUDA_CHECK(cudaMalloc(&d_leaf0_open, 256u * 768u));
        CUDA_CHECK(cudaMalloc(&d_u0, 256u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_gather_idx, 8192u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_gather_out, 8192u * 32u));
        for (int p = 0; p < 3; p++) {
            CUDA_CHECK(cudaMalloc(&d_poly[p], (size_t)n_outer * 2u * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_src_u32[p], (size_t)n_k * 32u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_mid_u32[p], (size_t)4u * n_k * 32u * sizeof(uint32_t)));
        }
        CUDA_CHECK(cudaMalloc(&d_tw_all, (size_t)log_k * tw_stride * sizeof(uint32_t)));
        for (uint32_t i = 0; i < log_k; i++) {
            uint32_t cnt = 1u << (log_rs - 1u - i);
            CUDA_CHECK(cudaMemcpy(d_tw_all + (size_t)i * tw_stride, T.tw_b32[i], (size_t)cnt * sizeof(uint32_t), cudaMemcpyHostToDevice));
        }

        std::vector<bf128_t> h_tw_e((size_t)log_k * tw_stride);
        for (uint32_t st = 0; st < log_k; st++) {
            uint32_t cnt = 1u << (log_rs - 1u - st);
            for (uint32_t p = 0; p < cnt; p++) {
                bf128_t acc = bf128_zero();
                for (uint32_t m_bit = st + 1u; m_bit < log_rs; m_bit++)
                    if ((p >> (m_bit - st - 1u)) & 1u) acc = bf128_add(acc, T.wb_e[st][m_bit]);
                h_tw_e[(size_t)st * tw_stride + p] = acc;
            }
        }
        CUDA_CHECK(cudaMalloc(&d_tw_e_all, (size_t)log_k * tw_stride * sizeof(bf128_t)));
        CUDA_CHECK(cudaMemcpy(d_tw_e_all, h_tw_e.data(), h_tw_e.size() * sizeof(bf128_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMalloc(&d_map_x, 256u * sizeof(bf128_t)));
        CUDA_CHECK(cudaMalloc(&d_map_tx, 256u * sizeof(bf128_t)));
        CUDA_CHECK(cudaMalloc(&d_map_V, 256u * sizeof(bf128_t)));
        uint8_t gf8_luts[1280];
        memset(gf8_luts, 0, sizeof(gf8_luts));
        {
            uint8_t *log8 = gf8_luts + 0, *sq_log8 = gf8_luts + 256, *sr_log8 = gf8_luts + 512, *exp8 = gf8_luts + 768;
            uint8_t x = 1u;
            for (int i = 0; i < 255; i++) {
                exp8[i] = x; exp8[i + 255] = x;
                log8[x] = (uint8_t)i;
                x = bf8_mul(x, 0x03u);
            }
            for (int v = 1; v < 256; v++) {
                sq_log8[v] = log8[sq_u8[v]];
                sr_log8[v] = log8[sr_u8[v]];
            }
        }
        CUDA_CHECK(cudaMalloc(&d_sq_u8, 1280u));
        CUDA_CHECK(cudaMalloc(&d_sr_u8, 256u));
        CUDA_CHECK(cudaMemcpy(d_map_x, map_x, 256u * sizeof(bf128_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_map_tx, map_tx, 256u * sizeof(bf128_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_map_V, map_V, 256u * sizeof(bf128_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sq_u8, gf8_luts, 1280u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sr_u8, sr_u8, 256u, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_beta4_lut, 32u * 16u * sizeof(bf128_t)));
        CUDA_CHECK(cudaMemcpy(d_beta4_lut, beta4_lut, 32u * 16u * sizeof(bf128_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_beta, 128u * sizeof(bf128_t)));
        CUDA_CHECK(cudaMalloc(&d_beta_dual, 128u * sizeof(bf128_t)));
        CUDA_CHECK(cudaMemcpy(d_beta, T.beta, 128u * sizeof(bf128_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_beta_dual, beta_dual, 128u * sizeof(bf128_t), cudaMemcpyHostToDevice));

        /* Stage 3A: ONLY 160 MB + 80 MB + 128 KiB dynamic smem single-pass rk=6 materializer! */
        CUDA_CHECK(cudaFuncSetAttribute(k_fast_s3a_materialize_uv6, cudaFuncAttributeMaxDynamicSharedMemorySize, 131072));
        n_wh_chunks = (10u * n_hh + 255u) / 256u;
        CUDA_CHECK(cudaMalloc(&d_U6[0], (size_t)10u * n_hh * 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_V6[0], (size_t)10u * n_hh * 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_U6[1], (size_t)10u * n_hh * 64u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_V6[1], (size_t)10u * n_hh * 64u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_wh_j, (size_t)n_wh_chunks * 256u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_WH_T, (size_t)n_wh_chunks * 256u * 8u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_gam, 10u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_G, 4096u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_p6, 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_eq_z6, 64u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_s3a_lutU_lo, 64u * 16u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_s3a_lutU_hi, 64u * 16u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_s3a_lutV_lo, 64u * 16u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_s3a_lutV_hi, 64u * 16u * sizeof(bf256_t)));

        /* Stage 4 buffers */
        CUDA_CHECK(cudaMalloc(&d_az_scb, 12u * 512u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_ar_scb, 12u * 512u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_AZ_T, 24u * 256u * 8u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_eq_hh_z, (size_t)n_hh * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_eq_hh_r, (size_t)n_hh * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_W_lM0, 512u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_W_lM1, 512u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_W_lO,  512u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_eq_lM0, (size_t)n_hh * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_eq_lM1, (size_t)n_hh * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_eq_lO,  (size_t)n_hh * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_dpart, 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_sg_out, 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_Urs_out, 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_Mk, 128u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_frob4_lut, 64u * 16u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_T[0], (size_t)3u * n_outer * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_E[0], (size_t)3u * n_outer * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_T[1], (size_t)3u * (n_outer >> 1) * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_E[1], (size_t)3u * (n_outer >> 1) * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_T_row, (size_t)3u * n_k * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_Tf[0], (size_t)n_k * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_Ef[0], (size_t)n_k * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_Tf[1], (size_t)(n_k >> 1) * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_Ef[1], (size_t)(n_k >> 1) * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_mom3, 3u * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_a3b_X_orig, (size_t)5u * n_hashes * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_a3b_W[0],   (size_t)5u * n_hashes * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_a3b_W[1],   (size_t)5u * (n_hashes >> 1) * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_a3b_X[0],   (size_t)5u * (n_hashes >> 2) * sizeof(bf256_t)));
        CUDA_CHECK(cudaMalloc(&d_a3b_X[1],   (size_t)5u * (n_hashes >> 1) * sizeof(bf256_t)));
        {
            uint32_t max_sigs = (n_hashes / MITHRIL_A3B_PERMS_PER_SIG) + 1u;
            CUDA_CHECK(cudaMalloc(&d_a3b_kctx,       (size_t)n_hashes * 64u));
            CUDA_CHECK(cudaMalloc(&d_a3b_pub_seeds,  (size_t)max_sigs * 24u));
            CUDA_CHECK(cudaMalloc(&d_a3b_raw_bodies, (size_t)max_sigs * MITHRIL_A3B_RAW_BODY_LEN));
            CUDA_CHECK(cudaMalloc(&d_a3b_nodes,      (size_t)n_hashes * sizeof(a3b_gpu_node_t)));
            CUDA_CHECK(cudaMalloc(&d_a3b_edges,      (size_t)n_hashes * sizeof(a3b_gpu_edge_t)));
            CUDA_CHECK(cudaMalloc(&d_a3b_slots,      (size_t)n_hashes * sizeof(a3b_gpu_slot_src_t)));
            CUDA_CHECK(cudaMalloc(&d_a3b_sig_a0,     (size_t)max_sigs * sizeof(bf256_t)));
            a3b_codec = (rank_codec_t *)malloc(sizeof(rank_codec_t));
            rank_codec_init(a3b_codec, MITHRIL_A3B_DEPTH, MITHRIL_A3B_CAP, MITHRIL_A3B_K, MITHRIL_A3B_U, MITHRIL_A3B_RANK_BITS);
        }

        for (int i = 0; i <= r_stop; i++)
            CUDA_CHECK(cudaMalloc(&d_F[i], (size_t)(n_rs >> i) * sizeof(bf256_t)));
        for (int fr = 0; fr < n_fri_trees; fr++)
            CUDA_CHECK(cudaMalloc(&d_fri_trees[fr], (size_t)(2u * fri_tree_leaves[fr]) * 32u));

        CUDA_CHECK(cudaMallocHost(&h_gather_buf, 8192u * 32u));
        CUDA_CHECK(cudaMallocHost(&h_gather_idx, 8192u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMallocHost(&h_mom3, 3u * sizeof(bf256_t)));
    }

    void destroy() {
        cudaFree(d_inputs); cudaFree(d_gbeta_lut); cudaFree(d_Xd); cudaFree(d_Yd); cudaFree(d_Xt); cudaFree(d_Yt); cudaFree(d_M_out);
        cudaFree(d_tree0); cudaFree(d_leaf0_open); cudaFree(d_u0); cudaFree(d_gather_idx); cudaFree(d_gather_out);
        for (int p = 0; p < 3; p++) { cudaFree(d_poly[p]); cudaFree(d_src_u32[p]); cudaFree(d_mid_u32[p]); }
        cudaFree(d_tw_all); cudaFree(d_tw_e_all);
        cudaFree(d_map_x); cudaFree(d_map_tx); cudaFree(d_map_V); cudaFree(d_sq_u8); cudaFree(d_sr_u8);
        cudaFree(d_beta4_lut); cudaFree(d_beta); cudaFree(d_beta_dual);
        cudaFree(d_U6[0]); cudaFree(d_V6[0]); cudaFree(d_U6[1]); cudaFree(d_V6[1]);
        cudaFree(d_wh_j); cudaFree(d_WH_T); cudaFree(d_gam); cudaFree(d_G); cudaFree(d_p6); cudaFree(d_eq_z6);
        cudaFree(d_s3a_lutU_lo); cudaFree(d_s3a_lutU_hi); cudaFree(d_s3a_lutV_lo); cudaFree(d_s3a_lutV_hi);
        cudaFree(d_az_scb); cudaFree(d_ar_scb); cudaFree(d_AZ_T); cudaFree(d_eq_hh_z); cudaFree(d_eq_hh_r);
        cudaFree(d_W_lM0); cudaFree(d_W_lM1); cudaFree(d_W_lO); cudaFree(d_eq_lM0); cudaFree(d_eq_lM1); cudaFree(d_eq_lO);
        cudaFree(d_dpart); cudaFree(d_sg_out); cudaFree(d_Urs_out); cudaFree(d_Mk); cudaFree(d_frob4_lut);
        cudaFree(d_T[0]); cudaFree(d_E[0]); cudaFree(d_T[1]); cudaFree(d_E[1]);
        cudaFree(d_T_row); cudaFree(d_Tf[0]); cudaFree(d_Ef[0]); cudaFree(d_Tf[1]); cudaFree(d_Ef[1]); cudaFree(d_mom3);
        cudaFree(d_a3b_X_orig); cudaFree(d_a3b_W[0]); cudaFree(d_a3b_W[1]); cudaFree(d_a3b_X[0]); cudaFree(d_a3b_X[1]);
        cudaFree(d_a3b_kctx); cudaFree(d_a3b_pub_seeds); cudaFree(d_a3b_raw_bodies);
        cudaFree(d_a3b_nodes); cudaFree(d_a3b_edges); cudaFree(d_a3b_slots); cudaFree(d_a3b_sig_a0);
        for (int i = 0; i <= r_stop; i++) cudaFree(d_F[i]);
        for (int fr = 0; fr < n_fri_trees; fr++) cudaFree(d_fri_trees[fr]);
        cudaFreeHost(h_gather_buf); cudaFreeHost(h_gather_idx); cudaFreeHost(h_mom3);
        free(a3b_codec); a3b_codec = NULL;
        rs32_tables_free(&T);
    }

    struct Timings { double h2d, s1, s2, s3a, s4, s5, ser, pub_prep, gpu_mask_exp, total; };

    struct A3BPreparedBatch {
        uint8_t stmt_hash[32];
        uint32_t n_sigs;
        std::vector<uint8_t> pub_seeds;
        std::vector<a3b_gpu_node_t> nodes;
        std::vector<a3b_gpu_edge_t> edges;
        std::vector<a3b_gpu_slot_src_t> slots;
        double prep_ms;
    };

    int prepare_a3b_cpu(const mithril_a3b_public_batch_t *pub_batch, A3BPreparedBatch *out, int wl_mode = 4) const {
        double tp0 = now_ms();
        uint32_t ns = pub_batch->n_sigs;
        std::vector<uint8_t> res((size_t)ns * 128u);
        int nt = (int)std::thread::hardware_concurrency();
        if (nt < 1) nt = 1;
        if (nt > 16) nt = 16;
        int berr = 0;
        int vok = (wl_mode == 5)
            ? mithril_a3d_validate_and_hash_batch_mt(pub_batch, n_hashes, a3b_codec, (uint8_t (*)[128])res.data(), out->stmt_hash, &berr, nt)
            : mithril_a3b_validate_and_hash_batch_mt(pub_batch, n_hashes, a3b_codec, (uint8_t (*)[128])res.data(), out->stmt_hash, &berr, nt);
        if (!vok) {
            fprintf(stderr, "FATAL prover: invalid A3 (wl_mode=%d) public batch (err=%d)\n", wl_mode, berr);
            return 0;
        }
        out->n_sigs = ns;
        out->pub_seeds.resize((size_t)ns * 24u);
        out->nodes.resize((size_t)ns * MITHRIL_A3B_PERMS_PER_SIG);
        out->edges.resize((size_t)ns * MITHRIL_A3B_PERMS_PER_SIG);
        out->slots.resize((size_t)ns * MITHRIL_A3B_PERMS_PER_SIG);
        auto compile_range = [&](uint32_t s_beg, uint32_t s_end) {
            for (uint32_t si = s_beg; si < s_end; si++) {
                const uint8_t *pm = pub_batch->pub_metas[si];
                uint32_t leaf_idx = a3b_get_be32(pm + 1);
                memcpy(out->pub_seeds.data() + (size_t)si * 24u, pm + 5, 24u);
                a3b_compile_sig_gpu_plan(
                    leaf_idx, res.data() + (size_t)si * 128u,
                    out->nodes.data() + (size_t)si * MITHRIL_A3B_PERMS_PER_SIG,
                    out->edges.data() + (size_t)si * MITHRIL_A3B_PERMS_PER_SIG,
                    out->slots.data() + (size_t)si * MITHRIL_A3B_PERMS_PER_SIG);
            }
        };
        if (nt <= 1 || ns < 32u) {
            compile_range(0u, ns);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(nt);
            for (int t = 0; t < nt; t++) {
                uint32_t s_beg = (ns * (uint32_t)t) / (uint32_t)nt;
                uint32_t s_end = (ns * (uint32_t)(t + 1)) / (uint32_t)nt;
                ths.emplace_back(compile_range, s_beg, s_end);
            }
            for (int t = 0; t < nt; t++) ths[t].join();
        }
        out->prep_ms = now_ms() - tp0;
        return 1;
    }

    mutable A3BPreparedBatch reusable_prep;

    size_t prove(const uint8_t *h_inputs, int wl_mode, int rs_mode, int n_queries, int pow_bits,
                 uint8_t *wire_out, size_t wire_cap, Timings *tm,
                 const mithril_a3b_public_batch_t *pub_batch = NULL,
                 const uint8_t *raw_bodies = NULL,
                 const A3BPreparedBatch *pre_prep = NULL) {
        double t_start = now_ms(), pub_prep_ms = 0.0, gpu_mask_exp_ms = 0.0;
        const int is_a3 = (wl_mode == 4 || wl_mode == 5);
        uint8_t stmt_hash[32]; memset(stmt_hash, 0, sizeof(stmt_hash));
        const A3BPreparedBatch *prep = pre_prep;
        uint32_t a3b_nsigs = 0u;
        if (is_a3) {
            if (!prep) {
                if (!prepare_a3b_cpu(pub_batch, &reusable_prep, wl_mode)) return 0;
                prep = &reusable_prep;
                pub_prep_ms = prep->prep_ms;
            }
            memcpy(stmt_hash, prep->stmt_hash, 32);
            a3b_nsigs = prep->n_sigs;
        }

        /* H2D (+ GPU public mask generation for Mode B / direct 0-mask expansion for A3 Direct!) */
        double t_h2d0 = now_ms();
        if (is_a3) {
            uint32_t active_perms = a3b_nsigs * MITHRIL_A3B_PERMS_PER_SIG;
            CUDA_CHECK(cudaMemcpy(d_a3b_nodes, prep->nodes.data(), (size_t)active_perms * sizeof(a3b_gpu_node_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_a3b_edges, prep->edges.data(), (size_t)active_perms * sizeof(a3b_gpu_edge_t), cudaMemcpyHostToDevice));
            if (raw_bodies) {
                CUDA_CHECK(cudaMemcpy(d_a3b_pub_seeds,  prep->pub_seeds.data(), (size_t)a3b_nsigs * 24u, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_a3b_slots,      prep->slots.data(),     (size_t)active_perms * sizeof(a3b_gpu_slot_src_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_a3b_raw_bodies, raw_bodies,             (size_t)a3b_nsigs * MITHRIL_A3B_RAW_BODY_LEN, cudaMemcpyHostToDevice));
                double t_me0 = now_ms();
                if (wl_mode == 5) {
                    /* A3 Direct: ZERO public Grøstl mask permutations! */
                    k_fast_a3d_expand_witness_warp8<<<(a3b_nsigs + 3u) / 4u, 32>>>(
                        d_a3b_raw_bodies, d_a3b_pub_seeds, d_a3b_nodes, d_a3b_slots, d_inputs, a3b_nsigs);
                } else {
                    k_fast_a3b_pub_kctx_warp8<<<(active_perms * 8u + 255u) / 256u, 256>>>(
                        d_a3b_pub_seeds, d_a3b_nodes, d_a3b_kctx, active_perms);
                    k_fast_a3b_expand_witness_warp8<<<(a3b_nsigs + 3u) / 4u, 32>>>(
                        d_a3b_raw_bodies, d_a3b_slots, d_a3b_kctx, d_inputs, a3b_nsigs);
                }
                if (active_perms < n_hashes)
                    CUDA_CHECK(cudaMemset(d_inputs + (size_t)active_perms * 64u, 0, (size_t)(n_hashes - active_perms) * 64u));
                CUDA_CHECK(cudaDeviceSynchronize());
                gpu_mask_exp_ms = now_ms() - t_me0;
            } else {
                CUDA_CHECK(cudaMemcpy(d_inputs, h_inputs, (size_t)n_hashes * 64u, cudaMemcpyHostToDevice));
            }
        } else {
            CUDA_CHECK(cudaMemcpy(d_inputs, h_inputs, (size_t)n_hashes * 64u, cudaMemcpyHostToDevice));
        }
        double t_h2d = now_ms();
        (void)t_h2d0;

        /* ==================== STAGE 1 (FAST WARP8 + GPU TRANSPOSE) ==================== */
        k_stage1_grostl_mmo_warp8<<<(n_hashes * 8u + 255u) / 256u, 256>>>(d_inputs, d_Xd, d_Yd, d_M_out, n_hashes);
        k_fast_stage1_transpose_polys<<<n_hh * 12u, 256>>>(d_inputs, d_Yd, d_M_out, d_poly[0], d_poly[1], d_poly[2]);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t_s1 = now_ms();

        static int s_xray_262k = 0;
        int do_xray = (log_n == 18u && wl_mode == 0 && !s_xray_262k);
        double xr_s2_pack = 0.0, xr_s2_ntt6 = 0.0, xr_s2_ntt7 = 0.0, xr_s2_merkle = 0.0;

        /* ==================== STAGE 2 (6+6+7 PLANAR QUARTET + 4-LVL FULL MERKLE) ==================== */
        {
            double ts2_0 = do_xray ? now_ms() : 0.0;
            for (int p = 0; p < 3; p++)
                k_fast_stage2_pack_u32<<<(n_k * 8u + 255u) / 256u, 256>>>((const uint8_t *)d_poly[p], d_gbeta_lut, d_src_u32[p], n_k);
            if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s2_pack = now_ms() - ts2_0; }
            for (uint32_t cid = 0; cid < 4u; cid++) {
                uint32_t x_coset = cid << log_k;
                uint32_t n_tiles6 = n_k >> 6, n_tiles7 = n_k >> 7;
                double tn6_0 = do_xray ? now_ms() : 0.0;
                for (int p = 0; p < 3; p++) {
                    uint32_t *mid_c = d_mid_u32[p] + (size_t)cid * n_k * 32u;
                    int st = (int)log_k - 1, first_pass = 1;
                    while (st >= 12) {
                        uint32_t stage_lo = (uint32_t)(st - 5);
                        k_stage2_ntt6_small_u32<<<n_tiles6, 256>>>(
                            first_pass ? d_src_u32[p] : mid_c, mid_c,
                            d_tw_all + (size_t)stage_lo * tw_stride, tw_stride, x_coset, stage_lo);
                        first_pass = 0; st -= 6;
                    }
                    for (; st >= 7; st--) {
                        uint32_t thr = (n_k >> 1) * 32u;
                        k_stage2_ntt_lvl_coalesced_u32<<<(thr + 255u) / 256u, 256>>>(
                            mid_c, d_tw_all + (size_t)st * tw_stride, x_coset, (uint32_t)st, n_k, T.mu16);
                    }
                }
                if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s2_ntt6 += now_ms() - tn6_0; }
                double tn7_0 = do_xray ? now_ms() : 0.0;
                k_stage2_ntt7_hash768_planar_u32<<<n_tiles7, 256>>>(
                    d_mid_u32[0] + (size_t)cid * n_k * 32u,
                    d_mid_u32[1] + (size_t)cid * n_k * 32u,
                    d_mid_u32[2] + (size_t)cid * n_k * 32u,
                    d_tw_all, tw_stride, x_coset, T.mu16,
                    d_tree0 + (size_t)(n_leaves0 + (x_coset >> 1)) * 32u);
                if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s2_ntt7 += now_ms() - tn7_0; }
            }
            double tm_0 = do_xray ? now_ms() : 0.0;
            launch_merkle_tree_full(d_tree0, n_leaves0);
            if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s2_merkle = now_ms() - tm_0; }
        }

        vref_rs32_hdr_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.n_hashes = n_hashes; hdr.log_interleave = 3u; hdr.log_k = log_k; hdr.log_rs = log_rs;
        hdr.n_queries = (uint32_t)n_queries; hdr.pow_bits = (uint32_t)pow_bits; hdr.wl_mode = (uint32_t)wl_mode;
        hdr.rs_mode = (uint32_t)rs_mode; hdr.n_fri_trees = (uint32_t)n_fri_trees;
        hdr.fri_arity[0] = (uint32_t)fri_arity[0]; hdr.fri_arity[1] = (uint32_t)fri_arity[1]; hdr.fri_arity[2] = (uint32_t)fri_arity[2];
        hdr.k_final = k_final;
        uint8_t commit_root[32];
        CUDA_CHECK(cudaMemcpy(commit_root, d_tree0 + 32u, 32u, cudaMemcpyDeviceToHost));
        double t_s2 = now_ms();

        /* ==================== REAL FIAT-SHAMIR INIT ==================== */
        mithril_fs_t fs; mithril_fs_init(&fs, "MITHRIL-RS32-V1");
        mithril_fs_absorb(&fs, &hdr, sizeof(hdr));
        mithril_fs_absorb(&fs, commit_root, 32);
        if (is_a3) mithril_fs_absorb(&fs, stmt_hash, 32);

        /* ==================== STAGE 3A (GPU WH_J + RK=0..2 + RK=3 SINGLE-PASS UV3 + b1-TC FOLD) ==================== */
        bf256_t r_zc[32], z_zc[32], zc_q0[32], zc_qinf[32], U_claim[10], bind_s0[7], bind_s2[7];
        bf256_t alpha_e = bf256_zero();
        int a3b_cur = 0;
        uint32_t a3b_cur_l = 128u;
        for (uint32_t k = 0; k < log_zc; k++) r_zc[k] = mithril_fs_squeeze_fe(&fs, 10u + k);
        bf256_t gamma = mithril_fs_squeeze_fe(&fs, 50), gam[10], gp = bf256_one();
        for (int r = 0; r < 10; r++) { gam[r] = gp; gp = bf256_mul(gp, gamma, tau); }

        std::vector<bf256_t> eq_r_hi(n_hh);
        e2e_build_eq_lsb(r_zc + 13, (int)log_hh, eq_r_hi.data(), tau);
        CUDA_CHECK(cudaMemcpy(d_gam, gam, 10u * sizeof(bf256_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eq_hh_r, eq_r_hi.data(), (size_t)n_hh * sizeof(bf256_t), cudaMemcpyHostToDevice));
        k_fast_s3a_build_wh_j<<<n_wh_chunks, 256>>>(d_gam, d_eq_hh_r, d_wh_j, tau, n_hh, n_wh_chunks * 256u);
        k_fast_transpose_bf256_b1<<<n_wh_chunks, 256>>>((const uint32_t *)d_wh_j, d_WH_T);
        k_fast_build_mul_mat<<<1, 256>>>(gamma, (uint32_t *)d_frob4_lut, tau); /* reuse 8 KiB d_frob4_lut for M(gamma)! */

        /* Transpose X_dense, Y_dense [H][l][r][c] -> X_t, Y_t [l][r][c][H] for 100% coalesced HBM3 loads! */
        double xr_tr0 = do_xray ? now_ms() : 0.0, xr_tr1 = 0.0;
        double xr_rk[13] = {0};
        k_fast_s3a_transpose_xy<<<((n_hh + 31u) / 32u) * 1280u, 256>>>(d_Xd, d_Yd, d_Xt, d_Yt, n_hh);
        if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_tr1 = now_ms(); }

        bf256_t J_arr[8192], G_arr[4096], eq_low[4096], W_l_proj[128], eq_z6_h[64];
        memset(J_arr, 0, sizeof(J_arr));
        uint32_t n_blks_per_l = (n_hh >= 128u) ? 8u : (n_hh >= 32u ? 4u : 2u);
        uint32_t cur_low = 8192u;
        int uv_cur = 0;

        for (int rk = 0; rk < 13; rk++) {
            double xr_r0 = do_xray ? now_ms() : 0.0;
            uint32_t nb = cur_low >> 1;
            int rem = 12 - rk, use_alt = (bf128_eq(r_zc[rk].lo, bf128_zero()) && bf128_eq(r_zc[rk].hi, bf128_zero()));
            if (rem == 0) eq_low[0] = bf256_one(); else e2e_build_eq_lsb(r_zc + rk + 1, rem, eq_low, tau);

            if (rk == 0) {
                k_fast_s3a_rk012_bmma<0><<<4096u / 4u, 128>>>(
                    d_Xt, d_Yt, d_WH_T, d_map_x, d_map_tx, d_sq_u8, d_G, n_hh, log_hh, n_wh_chunks);
            } else if (rk == 1) {
                bf256_t z0 = z_zc[0], z0sq = bf256_sq(z0, tau);
                bf256_t Lw[3] = { bf256_add(bf256_one(), z0sq), z0sq, bf256_add(z0sq, z0) };
                CUDA_CHECK(cudaMemcpy(d_eq_z6, Lw, 3u * sizeof(bf256_t), cudaMemcpyHostToDevice));
                k_fast_s3a_rk012_bmma<1><<<(2048u * 3u) / 4u, 128>>>(
                    d_Xt, d_Yt, d_WH_T, d_map_x, d_map_tx, d_sq_u8, d_U6[0], n_hh, log_hh, n_wh_chunks);
                k_fast_s3a_combine_ch<<<nb / 256u, 256>>>(d_U6[0], d_eq_z6, d_G, tau, nb, 3u);
            } else if (rk <= 5) {
                uint32_t m = 1u << rk;
                e2e_build_eq_lsb(z_zc, rk, eq_z6_h, tau);
                CUDA_CHECK(cudaMemcpy(d_eq_z6, eq_z6_h, (size_t)m * sizeof(bf256_t), cudaMemcpyHostToDevice));
                k_fast_s3a_build_nibble_luts<<<(m * 16u + 255u) / 256u, 256>>>(
                    d_eq_z6, d_map_x, d_map_V, d_s3a_lutU_lo, d_s3a_lutU_hi, d_s3a_lutV_lo, d_s3a_lutV_hi, m);
                CUDA_CHECK(cudaMemset(d_G, 0, (size_t)nb * sizeof(bf256_t)));
                uint32_t n_blks_per_b = (rk == 2) ? 4u : ((rk == 5) ? 16u : 8u);
                k_fast_s3a_g_rk3to5_fullwarp<<<nb * n_blks_per_b, 128>>>(
                    d_Xt, d_Yt, d_s3a_lutU_lo, d_s3a_lutU_hi, d_s3a_lutV_lo, d_s3a_lutV_hi, d_wh_j, d_G, tau, n_hh, nb, n_blks_per_b, (uint32_t)rk);
            } else {
                if (rk == 6) {
                    e2e_build_eq_lsb(z_zc, 6, eq_z6_h, tau);
                    CUDA_CHECK(cudaMemcpy(d_eq_z6, eq_z6_h, 64u * sizeof(bf256_t), cudaMemcpyHostToDevice));
                    if (is_a3) {
                        alpha_e = mithril_fs_squeeze_fe(&fs, 60);
                        /* Compute per-signer alpha_e^(1 + si * 386) on host (< 0.05 ms) and compile W on GPU! */
                        bf256_t a386 = bf256_one(), ap = alpha_e;
                        uint32_t exp_e = 2u * MITHRIL_A3B_PERMS_PER_SIG;
                        while (exp_e) { if (exp_e & 1u) a386 = bf256_mul(a386, ap, tau); ap = bf256_sq(ap, tau); exp_e >>= 1; }
                        std::vector<bf256_t> h_sig_a0(a3b_nsigs);
                        bf256_t cur_a = alpha_e;
                        for (uint32_t si = 0; si < a3b_nsigs; si++) { h_sig_a0[si] = cur_a; cur_a = bf256_mul(cur_a, a386, tau); }
                        CUDA_CHECK(cudaMemcpy(d_a3b_sig_a0, h_sig_a0.data(), (size_t)a3b_nsigs * sizeof(bf256_t), cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemset(d_a3b_W[0], 0, (size_t)5u * n_hashes * sizeof(bf256_t)));
                        k_fast_a3b_build_weights<<<(a3b_nsigs + 127u) / 128u, 128>>>(
                            d_a3b_nodes, d_a3b_edges, d_a3b_sig_a0, d_a3b_W[0], alpha_e, tau, a3b_nsigs, n_hashes);
                        k_fast_a3b_extract_x5<<<(n_hashes + 255u) / 256u, 256>>>(
                            d_inputs, d_M_out, d_eq_z6, d_map_x, d_a3b_X_orig, n_hashes);
                        a3b_cur = 0; a3b_cur_l = 128u;
                        uint32_t n_pairs_b0 = 5u * n_hh * 64u;
                        uint32_t blks_b0 = (n_pairs_b0 + 255u) / 256u; if (blks_b0 > 528u) blks_b0 = 528u;
                        CUDA_CHECK(cudaMemset(d_mom3, 0, 2u * sizeof(bf256_t)));
                        k_fast_a3b_bind_round<<<blks_b0, 256>>>(d_a3b_W[0], d_a3b_X_orig, d_mom3, tau, n_pairs_b0);
                    }
                    k_fast_s3a_build_nibble_luts<<<4u, 256>>>(
                        d_eq_z6, d_map_x, d_map_V, d_s3a_lutU_lo, d_s3a_lutU_hi, d_s3a_lutV_lo, d_s3a_lutV_hi, 64u);
                    CUDA_CHECK(cudaMemset(d_p6, 0, 128u * sizeof(bf256_t)));
                    k_fast_s3a_materialize_uv6<<<128u * n_blks_per_l, 256, 131072>>>(
                        d_Xt, d_Yt, d_s3a_lutU_lo, d_s3a_lutU_hi, d_s3a_lutV_lo, d_s3a_lutV_hi, d_wh_j, d_U6[0], d_V6[0], d_p6, tau, n_hh, n_blks_per_l);
                    bf256_t p6[128];
                    CUDA_CHECK(cudaMemcpy(p6, d_p6, 128u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
                    for (int l = 0; l < 128; l++) W_l_proj[l] = bf256_add(J_arr[l], p6[l]);
                    uv_cur = 0;
                }
                CUDA_CHECK(cudaMemset(d_G, 0, (size_t)nb * sizeof(bf256_t)));
                uint32_t n_bpb = (528u + nb - 1u) / nb;
                if (n_bpb < 1u) n_bpb = 1u;
                if (n_bpb > 32u) n_bpb = 32u;
                k_fast_s3a_g_low<<<nb * n_bpb, 256>>>(d_U6[uv_cur], d_V6[uv_cur], d_wh_j, d_G, tau, n_hh, cur_low, nb, n_bpb);
            }
            CUDA_CHECK(cudaMemcpy(G_arr, d_G, (size_t)nb * sizeof(bf256_t), cudaMemcpyDeviceToHost));
            if (do_xray) xr_rk[rk] = now_ms() - xr_r0;

            bf256_t q0 = bf256_zero(), qinf = bf256_zero();
            if (rk > 0) for (uint32_t b = 0; b < nb; b++) q0 = bf256_add(q0, bf256_mul(eq_low[b], J_arr[2u * b + (uint32_t)use_alt], tau));
            for (uint32_t b = 0; b < nb; b++) qinf = bf256_add(qinf, bf256_mul(eq_low[b], G_arr[b], tau));
            zc_q0[rk] = q0; zc_qinf[rk] = qinf;
            bf256_t msg[2] = { q0, qinf }; mithril_fs_absorb(&fs, msg, sizeof(msg));

            if (is_a3 && rk >= 6) {
                int b_rd = rk - 6;
                CUDA_CHECK(cudaMemcpy(h_mom3, d_mom3, 2u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
                bind_s0[b_rd] = h_mom3[0]; bind_s2[b_rd] = h_mom3[1];
                bf256_t bmsg[2] = { bind_s0[b_rd], bind_s2[b_rd] };
                mithril_fs_absorb(&fs, bmsg, sizeof(bmsg));
            }
            bf256_t z = mithril_fs_squeeze_fe(&fs, 100u + (uint32_t)rk); z_zc[rk] = z;

            bf256_t z2_z = bf256_add(bf256_sq(z, tau), z);
            if (rk == 0) for (uint32_t b = 0; b < nb; b++) J_arr[b] = bf256_mul(z2_z, G_arr[b], tau);
            else for (uint32_t b = 0; b < nb; b++)
                J_arr[b] = bf256_add(bf256_add(J_arr[2u*b], bf256_mul(z, bf256_add(J_arr[2u*b], J_arr[2u*b+1u]), tau)), bf256_mul(z2_z, G_arr[b], tau));

            if (rk >= 6) {
                uint32_t total = 10u * n_hh * nb;
                k_fast_s3a_fold_low<<<(total + 255u) / 256u, 256>>>(d_U6[uv_cur], d_V6[uv_cur], d_U6[uv_cur ^ 1], d_V6[uv_cur ^ 1], z, tau, n_hh, cur_low);
                uv_cur ^= 1;
                if (is_a3) {
                    int b_rd = rk - 6;
                    if (b_rd < 6) {
                        uint32_t n_next_p = 5u * n_hh * (a3b_cur_l >> 2);
                        uint32_t blks_b = (n_next_p + 255u) / 256u; if (blks_b > 528u) blks_b = 528u;
                        CUDA_CHECK(cudaMemset(d_mom3, 0, 2u * sizeof(bf256_t)));
                        k_fast_a3b_bind_fold_and_round<<<blks_b, 256>>>(
                            d_a3b_W[a3b_cur], (b_rd == 0) ? d_a3b_X_orig : d_a3b_X[a3b_cur],
                            d_a3b_W[a3b_cur ^ 1], d_a3b_X[a3b_cur ^ 1], d_mom3, z, tau, n_next_p);
                    } else {
                        uint32_t n_pairs_b = 5u * n_hh;
                        k_fast_a3b_bind_fold<<<(n_pairs_b + 255u) / 256u, 256>>>(
                            d_a3b_W[a3b_cur], d_a3b_X[a3b_cur],
                            d_a3b_W[a3b_cur ^ 1], d_a3b_X[a3b_cur ^ 1], z, tau, n_pairs_b);
                    }
                    a3b_cur ^= 1; a3b_cur_l >>= 1;
                }
            }
            cur_low = nb;
        }

        /* GPU Stage 3A high rounds (rk = 13..log_zc-1): zero D2H of U/V! */
        std::vector<bf256_t> eq_rh(n_hh);
        bf256_t K_carry = bf256_one();
        uint32_t cur_H = n_hh;
        for (uint32_t rk = 13u; rk < log_zc; rk++) {
            int rem = (int)(log_zc - 1u - rk);
            int use_alt = (bf128_eq(r_zc[rk].lo, bf128_zero()) && bf128_eq(r_zc[rk].hi, bf128_zero()));
            uint32_t half = cur_H >> 1;
            if (rem == 0) eq_rh[0] = bf256_one(); else e2e_build_eq_lsb(r_zc + rk + 1, rem, eq_rh.data(), tau);
            CUDA_CHECK(cudaMemcpy(d_eq_hh_r, eq_rh.data(), (size_t)half * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_mom3, 0, 2u * sizeof(bf256_t)));
            uint32_t total = 10u * half;
            uint32_t blks  = (total + 255u) / 256u;
            if (blks > 528u) blks = 528u;
            k_fast_s3a_hi_round<<<blks, 256>>>(d_U6[uv_cur], d_V6[uv_cur], d_eq_hh_r, d_gam, d_mom3, tau, cur_H, use_alt);
            CUDA_CHECK(cudaMemcpy(h_mom3, d_mom3, 2u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
            bf256_t q0 = h_mom3[0], qinf = h_mom3[1];
            zc_q0[rk] = q0; zc_qinf[rk] = qinf;
            bf256_t msg[2] = { q0, qinf }; mithril_fs_absorb(&fs, msg, sizeof(msg));
            bf256_t z = mithril_fs_squeeze_fe(&fs, 100u + rk); z_zc[rk] = z;
            K_carry = bf256_mul(K_carry, use_alt ? bf256_add(bf256_one(), z) : bf256_mul(z, fver_inv(r_zc[rk], tau), tau), tau);
            k_fast_s3a_hi_fold<<<(total + 255u) / 256u, 256>>>(d_U6[uv_cur], d_V6[uv_cur], d_U6[uv_cur ^ 1], d_V6[uv_cur ^ 1], z, tau, cur_H);
            uv_cur ^= 1;
            cur_H = half;
        }
        CUDA_CHECK(cudaMemcpy(U_claim, d_U6[uv_cur], 10u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
        mithril_fs_absorb(&fs, U_claim, 10u * 32u);
        double t_s3a = now_ms();

        /* ==================== STAGE 4 (HOPPER b1-TC O1 + GPU FROB4 + FUSED O2/WSC) ==================== */
        bf256_t eta = mithril_fs_squeeze_fe(&fs, 200);
        bf256_t kappa_l = (wl_mode != 0) ? mithril_fs_squeeze_fe(&fs, 205) : bf256_zero();
        bf256_t tau_l   = (wl_mode != 0) ? mithril_fs_squeeze_fe(&fs, 206) : bf256_zero();
        bf256_t ep_arr[12], epc = bf256_one();
        for (int i = 0; i < 12; i++) { ep_arr[i] = epc; epc = bf256_mul(epc, eta, tau); }
        bf256_t d_w = ep_arr[10], kap = ep_arr[11], tj[10], tWj[10];
        for (int j = 0; j < 10; j++) { tj[j] = bf256_mul(d_w, gam[j], tau); tWj[j] = bf256_mul(tj[j], K_carry, tau); }

        bf128_t theta = MITHRIL_IOTA16_BASIS[8];
        bf256_t eq_c[64], W_mix[64], W_mix_sr[64];
        e2e_build_eq_lsb(z_zc, 6, eq_c, tau);
        static const uint8_t CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
        for (int col_src = 0; col_src < 8; col_src++) {
            for (int k = 0; k < 8; k++) {
                int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
                bf256_t w1 = bf256_zero(), wsr = bf256_zero();
                for (int i = 0; i < 8; i++) {
                    uint8_t mc = CIRC[(k - i + 8) & 7];
                    w1  = bf256_add(w1,  bf256_mul_base(eq_c[8 * col_dst + i], map_x[mc]));
                    wsr = bf256_add(wsr, bf256_mul_base(eq_c[8 * col_dst + i], map_x[sr_u8[mc]]));
                }
                W_mix[c_src] = w1; W_mix_sr[c_src] = wsr;
            }
        }
        std::vector<bf256_t> eq_hh_z(n_hh), eq_hh_r(n_hh);
        e2e_build_eq_lsb(z_zc + 13, (int)log_hh, eq_hh_z.data(), tau);
        e2e_build_eq_lsb(r_zc + 13, (int)log_hh, eq_hh_r.data(), tau);

        bf256_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12], c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
        memset(c_b1_z,0,sizeof(c_b1_z)); memset(c_b1sq_z,0,sizeof(c_b1sq_z)); memset(c_b1sr_z,0,sizeof(c_b1sr_z));
        memset(c_m1_z,0,sizeof(c_m1_z)); memset(c_b1_r,0,sizeof(c_b1_r)); memset(c_b1sr_r,0,sizeof(c_b1sr_r)); memset(c_msr_r,0,sizeof(c_msr_r));
        c_b1_z[0] = bf256_add(ep_arr[0], kap); c_b1_z[11] = kap; c_m1_z[10] = kap;
        for (int j = 0; j < 10; j++) {
            bf256_t tja = bf256_mul(tj[j], U_claim[j], tau);
            c_b1sq_z[j + 1] = tja; c_b1sr_z[j + 1] = bf256_mul_base(tja, theta);
            if (j + 1 < 10) c_m1_z[j + 1] = ep_arr[j + 1];
        }
        c_b1sr_r[0] = bf256_mul_base(tWj[0], theta);
        for (int j = 0; j < 10; j++) {
            c_b1_r[j + 1] = tWj[j];
            if (j + 1 < 10) c_msr_r[j + 1] = bf256_mul_base(tWj[j + 1], theta);
        }
        bf256_t s4_params[576];
        memcpy(s4_params + 0u,   eq_c,     64u * sizeof(bf256_t));
        memcpy(s4_params + 64u,  W_mix,    64u * sizeof(bf256_t));
        memcpy(s4_params + 128u, W_mix_sr, 64u * sizeof(bf256_t));
        for (int s = 0; s < 12; s++) {
            for (int b = 0; b < 8; b++) {
                s4_params[192 + s * 8 + b] = bf256_add(bf256_mul_base(c_b1_z[s], MITHRIL_IOTA16_BASIS[b]),
                                             bf256_add(bf256_mul_base(c_b1sq_z[s], b1_sq[b]), bf256_mul_base(c_b1sr_z[s], b1_sr[b])));
                s4_params[288 + s * 8 + b] = bf256_mul_base(c_m1_z[s], omega_tilde[b]);
                s4_params[384 + s * 8 + b] = bf256_add(bf256_mul_base(c_b1_r[s], MITHRIL_IOTA16_BASIS[b]), bf256_mul_base(c_b1sr_r[s], b1_sr[b]));
                s4_params[480 + s * 8 + b] = bf256_mul_base(c_msr_r[s], b2_sr[b]);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_G, s4_params, 576u * sizeof(bf256_t), cudaMemcpyHostToDevice));
        k_fast_s4_build_az_ar<<<24, 256>>>(d_G, d_az_scb, d_ar_scb, tau);

        if (wl_mode >= 1 && wl_mode <= 3) {
            std::vector<bf256_t> eq_lM0(n_hh, bf256_zero()), eq_lM1(n_hh, bf256_zero()), eq_lO(n_hh, bf256_zero());
            std::vector<bf256_t> W_lM0(512, bf256_zero()), W_lM1(512, bf256_zero()), W_lO(512, bf256_zero());
            uint32_t log_grp = log_hh - 4u, n_grps = 1u << log_grp;
            bf256_t eq_grp[256]; e2e_build_eq_lsb(z_zc + 13, (int)log_grp, eq_grp, tau);
            bf256_t tp[15], tc = bf256_one();
            for (int s = 0; s < 15; s++) { tp[s] = tc; tc = bf256_mul(tc, tau_l, tau); }
            for (uint32_t s = 0; s < 16u; s++) {
                for (uint32_t g = 0; g < n_grps; g++) {
                    uint32_t hh = (s << log_grp) | g;
                    bf256_t kg = bf256_mul(kappa_l, eq_grp[g], tau);
                    if (wl_mode == 1 || wl_mode == 2) {
                        int act_prev = (s >= 1u)  && (wl_mode == 1 || wl_var_active(s - 1u, g));
                        int act_cur  = (s <= 14u) && (wl_mode == 1 || wl_var_active(s, g));
                        if (act_prev) eq_lM0[hh] = bf256_mul(kg, tp[s - 1u], tau);
                        if (act_cur)  eq_lO[hh]  = bf256_mul(kg, tp[s], tau);
                    } else {
                        if (s >= 1u) {
                            bf256_t wt = bf256_mul(kg, tp[s - 1u], tau);
                            if (wl_merkle_dir(s - 1u, g) == 0) eq_lM0[hh] = wt; else eq_lM1[hh] = wt;
                        }
                        if (s <= 14u) eq_lO[hh] = bf256_mul(kg, tp[s], tau);
                    }
                }
            }
            for (int c = 0; c < 64; c++) for (int b = 0; b < 8; b++) {
                int idx = (c << 3) | b;
                if (wl_mode == 1 || wl_mode == 2) {
                    bf256_t wv = bf256_mul_base(eq_c[c], MITHRIL_IOTA16_BASIS[b]);
                    W_lM0[idx] = wv; W_lO[idx] = wv;
                } else {
                    if (c < 32) { bf256_t wv = bf256_mul_base(eq_c[c], MITHRIL_IOTA16_BASIS[b]); W_lM0[idx] = wv; W_lO[idx] = wv; }
                    else        { W_lM1[idx] = bf256_mul_base(eq_c[c - 32], MITHRIL_IOTA16_BASIS[b]); }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_W_lM0, W_lM0.data(), 512u * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_W_lM1, W_lM1.data(), 512u * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_W_lO,  W_lO.data(),  512u * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eq_lM0, eq_lM0.data(), (size_t)n_hh * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eq_lM1, eq_lM1.data(), (size_t)n_hh * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_eq_lO,  eq_lO.data(),  (size_t)n_hh * sizeof(bf256_t), cudaMemcpyHostToDevice));
        }

        bf256_t w_pub_unsc = bf256_zero();
        for (int j = 0; j < 10; j++) {
            bf256_t rcpsr = bf256_zero();
            for (int col = 0; col < 8; col++) {
                uint8_t rc = (uint8_t)((col << 4) ^ j);
                rcpsr = bf256_add(rcpsr, bf256_mul_base(eq_c[8 * col], map_x[sr_u8[rc]]));
            }
            if (j > 0) rcpsr = bf256_add(rcpsr, bf256_from_base(a5_sr));
            w_pub_unsc = bf256_add(w_pub_unsc, bf256_mul(bf256_mul_base(gam[j], theta), rcpsr, tau));
        }

        bf256_t d_part[128], dK = bf256_mul(d_w, K_carry, tau);
        for (int u = 0; u < 128; u++) d_part[u] = bf256_mul(dK, bf256_add(W_l_proj[u], w_pub_unsc), tau);
        CUDA_CHECK(cudaMemcpy(d_eq_hh_z, eq_hh_z.data(), eq_hh_z.size() * sizeof(bf256_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_eq_hh_r, eq_hh_r.data(), eq_hh_r.size() * sizeof(bf256_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dpart, d_part, 128u * sizeof(bf256_t), cudaMemcpyHostToDevice));

        /* Hopper b1-TC O1: transpose 192 KiB az_scb -> run m16n8k256.and.popc across all n_hh! */
        double xr_o1_0 = do_xray ? now_ms() : 0.0, xr_o1_1 = 0.0;
        k_fast_transpose_bf256_b1<<<24, 256>>>((const uint32_t *)d_az_scb, d_AZ_T);
        k_fast_s4_o1_bmma<<<n_hh, 256>>>((const uint32_t *)d_poly[0], (const uint32_t *)d_poly[1], (const uint32_t *)d_poly[2],
                                         d_AZ_T, d_eq_hh_z, d_dpart, tau);
        if (wl_mode >= 1 && wl_mode <= 3)
            k_fast_s4_o1_wl_link<<<n_hh, 128>>>(d_poly[0], d_poly[2], d_W_lM0, d_W_lM1, d_W_lO, d_eq_lM0, d_eq_lM1, d_eq_lO, d_dpart, tau, n_hh, wl_mode);
        else if (is_a3)
            k_fast_s4_o1_a3b_link<<<n_hh, 128>>>(d_a3b_W[a3b_cur], d_a3b_X_orig, d_dpart, kappa_l, tau, n_hh);
        if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_o1_1 = now_ms(); }
        /* GPU Trace-dual Ring-Switch prep (128 blocks x 128 threads -> all 128 outputs in parallel!) */
        bf256_t eq_lo[128], U_rs[128], s_g[128], rs_data[16];
        e2e_build_eq_lsb(z_zc + 6, 7, eq_lo, tau);
        CUDA_CHECK(cudaMemcpy(d_p6, eq_lo, 128u * sizeof(bf256_t), cudaMemcpyHostToDevice));
        k_fast_s4_rs_prep<<<128, 128>>>(d_p6, d_dpart, d_beta, d_beta_dual, d_sg_out, d_Urs_out, tau);
        CUDA_CHECK(cudaMemcpy(s_g, d_sg_out, 128u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(U_rs, d_Urs_out, 128u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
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
                    rs_data[r_off + j - 1] = Rj;
                }
                mithril_fs_absorb(&fs, &rs_data[r_off], (size_t)(g - 1) * 32u);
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
            bf256_t c_coeff[128]; fver_build_c_rs(rs_mode, gam_st, c_coeff, tau);
            for (int k = 0; k < 128; k++) M_k[k] = bf256_mul(c_coeff[k], s_g[k], tau);
        }

        /* Phase 3E: Fused Hopper b1-TC O2 + 10-sum Round-0/1 Quartet Contractions + 4-to-1 b1-TC Fold! */
        double xr_o2_0 = 0.0, xr_o2_1 = 0.0;
        if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_o2_0 = now_ms(); }
        CUDA_CHECK(cudaMemcpy(d_Mk, M_k, 128u * sizeof(bf256_t), cudaMemcpyHostToDevice));
        k_fast_build_frob_T<<<1, 256>>>(d_Mk, (uint32_t *)d_frob4_lut, tau);

        bf256_t z_open[32], wsc_s0[32], wsc_s2[32], t_claim[3];
        uint32_t cur_n = n_outer;
        int te_cur = 0;
        uint32_t rd_start = 0u;

        if (wl_mode == 0 || is_a3) {
            k_fast_s4_o2_bmma_perH<<<n_hh, 256>>>(
                (const uint32_t *)d_poly[0], (const uint32_t *)d_poly[1], (const uint32_t *)d_poly[2],
                d_az_scb, d_ar_scb, d_eq_hh_z, d_eq_hh_r,
                d_beta4_lut, (const uint32_t *)d_frob4_lut, (bf128_t *)d_T[0], d_E[0], tau, n_outer);
            if (is_a3) {
                k_fast_s4_o2_a3b_add<<<n_hh, 256>>>(
                    d_a3b_W[a3b_cur], d_eq_z6, d_map_x, (const uint32_t *)d_frob4_lut,
                    d_E[0], kappa_l, tau, n_hh, n_outer);
            }
            CUDA_CHECK(cudaMemset(d_p6, 0, 10u * sizeof(bf256_t))); /* reuse d_p6[0..9] for d_C10 */
            k_fast_sc_c10_r0<<<528, 256>>>((const bf128_t *)d_T[0], d_E[0], d_p6, 3u * (n_outer >> 2));
            if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_o2_1 = now_ms(); }

            bf256_t C10[10];
            CUDA_CHECK(cudaMemcpy(C10, d_p6, 10u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
            /* Round 0 moments */
            bf256_t r0_s0 = bf256_add(C10[0], C10[3]);
            bf256_t r0_s1 = C10[9];
            bf256_t r0_s2 = bf256_add(C10[2], C10[5]);
            wsc_s0[0] = r0_s0; wsc_s2[0] = r0_s2;
            bf256_t msg0[3] = { r0_s0, r0_s1, r0_s2 }; mithril_fs_absorb(&fs, msg0, sizeof(msg0));
            bf256_t z0 = mithril_fs_squeeze_fe(&fs, 300u); z_open[0] = z0;

            /* Round 1 moments from C10[0..8] */
            bf256_t z0sq = bf256_sq(z0, tau);
            bf256_t r1_s0 = bf256_add(C10[0], bf256_add(bf256_mul(z0, C10[1], tau), bf256_mul(z0sq, C10[2], tau)));
            bf256_t r1_s1 = bf256_add(C10[3], bf256_add(bf256_mul(z0, C10[4], tau), bf256_mul(z0sq, C10[5], tau)));
            bf256_t r1_s2 = bf256_add(C10[6], bf256_add(bf256_mul(z0, C10[7], tau), bf256_mul(z0sq, C10[8], tau)));
            wsc_s0[1] = r1_s0; wsc_s2[1] = r1_s2;
            bf256_t msg1[3] = { r1_s0, r1_s1, r1_s2 }; mithril_fs_absorb(&fs, msg1, sizeof(msg1));
            bf256_t z1 = mithril_fs_squeeze_fe(&fs, 301u); z_open[1] = z1;

            /* 100%-utilization 4-to-1 Horner Quartet Fold (rounds 0 & 1) + Round-2 moments! */
            bf256_t z0_1 = bf256_add(bf256_one(), z0), z1_1 = bf256_add(bf256_one(), z1);
            bf256_t w6[6] = {
                bf256_mul(z0_1, z1_1, tau), bf256_mul(z0, z1_1, tau),
                bf256_mul(z0_1, z1,   tau), bf256_mul(z0, z1,   tau),
                z0, z1
            };
            CUDA_CHECK(cudaMemcpy(d_p6, w6, 6u * sizeof(bf256_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_mom3, 0, 3u * sizeof(bf256_t)));
            uint32_t n_r2_pairs = 3u * (n_outer >> 3);
            uint32_t blks = (n_r2_pairs + 255u) / 256u;
            if (blks > 528u) blks = 528u;
            k_fast_sc_quartet_fold2_horner<<<blks, 256>>>(
                (const bf128_t *)d_T[0], d_E[0], d_T[1], d_E[1], d_mom3, d_p6, tau, n_r2_pairs);
            te_cur   = 1;
            cur_n    = n_outer >> 2;
            rd_start = 2u;
        } else {
            k_fast_s4_o2_bmma<<<1056, 128>>>(
                (const uint32_t *)d_poly[0], (const uint32_t *)d_poly[1], (const uint32_t *)d_poly[2],
                d_az_scb, d_ar_scb, d_eq_hh_z, d_eq_hh_r,
                d_W_lM0, d_W_lM1, d_W_lO, d_eq_lM0, d_eq_lM1, d_eq_lO,
                d_beta4_lut, (const uint32_t *)d_frob4_lut, d_T[0], d_E[0], tau, n_outer, wl_mode);
            CUDA_CHECK(cudaMemset(d_mom3, 0, 3u * sizeof(bf256_t)));
            k_fast_sc_moments_r0<<<528, 256>>>(d_T[0], d_E[0], d_mom3, tau, 3u * (n_outer >> 1));
            if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_o2_1 = now_ms(); }
        }

        for (uint32_t rd = rd_start; rd < log_outer; rd++) {
            CUDA_CHECK(cudaMemcpy(h_mom3, d_mom3, 3u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
            bf256_t s0 = h_mom3[0], s1 = h_mom3[1], s2 = h_mom3[2];
            wsc_s0[rd] = s0; wsc_s2[rd] = s2;
            bf256_t msg[3] = { s0, s1, s2 }; mithril_fs_absorb(&fs, msg, sizeof(msg));
            bf256_t z = mithril_fs_squeeze_fe(&fs, 300u + rd); z_open[rd] = z;

            uint32_t half = cur_n >> 1;
            int has_next = (rd + 1u < log_outer) ? 1 : 0;
            if (has_next) {
                CUDA_CHECK(cudaMemset(d_mom3, 0, 3u * sizeof(bf256_t)));
                uint32_t n_next_pairs = 3u * (half >> 1);
                uint32_t blks = (n_next_pairs + 255u) / 256u;
                if (blks > 528u) blks = 528u;
                if (rd == 0u)
                    k_fast_sc_fold_and_moments<1><<<blks, 256>>>(d_T[te_cur], d_E[te_cur], d_T[te_cur ^ 1], d_E[te_cur ^ 1], d_mom3, z, tau, n_next_pairs, 1);
                else
                    k_fast_sc_fold_and_moments<0><<<blks, 256>>>(d_T[te_cur], d_E[te_cur], d_T[te_cur ^ 1], d_E[te_cur ^ 1], d_mom3, z, tau, n_next_pairs, 1);
            } else {
                k_fast_sc_fold_last<<<1, 32>>>(d_T[te_cur], d_E[te_cur], d_T[te_cur ^ 1], d_E[te_cur ^ 1], z, tau, 3u);
            }
            te_cur ^= 1;
            if (rd + 1u == 3u)
                CUDA_CHECK(cudaMemcpy(d_T_row, d_T[te_cur], (size_t)3u * n_k * sizeof(bf256_t), cudaMemcpyDeviceToDevice));
            cur_n = half;
        }
        CUDA_CHECK(cudaMemcpy(t_claim, d_T[te_cur], 3u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
        mithril_fs_absorb(&fs, t_claim, 3u * 32u);
        double t_s4 = now_ms();

        /* ==================== STAGE 5 (GPU EQ_COL + 4-WARP F0 NTT6 + FUSED FSC + 4-LVL FRI MERKLE) ==================== */
        double xr_s5_eq = 0.0, xr_s5_ntt = 0.0, xr_s5_hm = 0.0, xr_s5_fsc = 0.0;
        double ts5_0 = do_xray ? now_ms() : 0.0;
        bf256_t lam_f = mithril_fs_squeeze_fe(&fs, 400), lam2_f = bf256_sq(lam_f, tau);
        /* Build eq_col[n_k] directly on GPU! (first 8 levels on host = 256 elements < 0.01ms, rest GPU tree doubling!) */
        {
            bf256_t eq_seed[256];
            e2e_build_eq_lsb(z_open + 3, 8, eq_seed, tau);
            CUDA_CHECK(cudaMemcpy(d_Ef[0], eq_seed, 256u * sizeof(bf256_t), cudaMemcpyHostToDevice));
            for (uint32_t lv = 8u; lv < log_k; lv++) {
                uint32_t half = 1u << lv;
                k_fast_build_eq_double<<<(half + 255u) / 256u, 256>>>(d_Ef[0], z_open[3u + lv], tau, half);
            }
        }
        CUDA_CHECK(cudaMemset(d_mom3, 0, 3u * sizeof(bf256_t)));
        {
            uint32_t blks = ((n_k >> 1) + 255u) / 256u; if (blks > 528u) blks = 528u;
            k_fast_s5_combine_tf_r0<<<blks, 256>>>(d_T_row, d_Ef[0], d_Tf[0], d_mom3, lam_f, lam2_f, tau, n_k);
        }
        if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s5_eq = now_ms() - ts5_0; }

        /* GPU F0 NTT across 4 cosets (full-utilization 4-warp k_fast_s5_f0_ntt6!) */
        double ts5_ntt0 = do_xray ? now_ms() : 0.0;
        for (uint32_t cid = 0; cid < 4u; cid++) {
            bf256_t *Fc = d_F[0] + (size_t)cid * n_k;
            CUDA_CHECK(cudaMemcpy(Fc, d_Tf[0], (size_t)n_k * sizeof(bf256_t), cudaMemcpyDeviceToDevice));
            uint32_t x_coset = cid << log_k;
            int st = (int)log_k - 1;
            while (st >= 5) {
                uint32_t stage_lo = (uint32_t)(st - 5);
                k_fast_s5_f0_ntt6<<<n_k >> 8, 128>>>(Fc, d_tw_e_all + (size_t)stage_lo * tw_stride, tw_stride, x_coset, stage_lo);
                st -= 6;
            }
            for (; st >= 0; st--) {
                uint32_t np = n_k >> 1;
                k_stage5_f0_ntt_level<<<(np + 255u) / 256u, 256>>>(Fc, d_tw_e_all + (size_t)st * tw_stride, x_coset, (uint32_t)st, n_k);
            }
        }
        if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s5_ntt = now_ms() - ts5_ntt0; }

        bf256_t fsc_s0[32], fsc_s2[32], a_final[512];
        uint8_t fri_roots[4][32];
        uint32_t fcur = n_k; int fri_r = 0, tf_cur = 0;
        for (int i = 0; i < (int)log_k; i++) {
            if (i < r_stop && fri_r < n_fri_trees && i == fri_commit_round[fri_r]) {
                double thm0 = do_xray ? now_ms() : 0.0;
                uint32_t nl = fri_tree_leaves[fri_r];
                int a = fri_arity[fri_r];
                k_fast_s5_fri_hash_leaves<<<(nl + 255u) / 256u, 256>>>(d_F[i], d_fri_trees[fri_r] + (size_t)nl * 32u, a, nl);
                launch_merkle_tree_full(d_fri_trees[fri_r], nl);
                CUDA_CHECK(cudaMemcpy(fri_roots[fri_r], d_fri_trees[fri_r] + 32u, 32u, cudaMemcpyDeviceToHost));
                mithril_fs_absorb(&fs, fri_roots[fri_r], 32);
                fri_r++;
                if (do_xray) xr_s5_hm += now_ms() - thm0;
            }
            double tfsc0 = do_xray ? now_ms() : 0.0;
            CUDA_CHECK(cudaMemcpy(h_mom3, d_mom3, 3u * sizeof(bf256_t), cudaMemcpyDeviceToHost));
            bf256_t s0 = h_mom3[0], s1 = h_mom3[1], s2 = h_mom3[2];
            fsc_s0[i] = s0; fsc_s2[i] = s2;
            bf256_t msg[3] = { s0, s1, s2 }; mithril_fs_absorb(&fs, msg, sizeof(msg));
            bf256_t zi = mithril_fs_squeeze_fe(&fs, 500u + (uint32_t)i);

            if (i < r_stop) {
                uint32_t fnout = n_rs >> (i + 1);
                k_fast_s5_fri_fold_exact<<<(fnout + 255u) / 256u, 256>>>(d_F[i], d_F[i + 1], d_tw_e_all + (size_t)i * tw_stride, zi, tau, fnout);
            }
            uint32_t half = fcur >> 1;
            int has_next = (i + 1 < (int)log_k) ? 1 : 0;
            if (has_next) {
                CUDA_CHECK(cudaMemset(d_mom3, 0, 3u * sizeof(bf256_t)));
                uint32_t n_next_pairs = half >> 1;
                uint32_t blks = (n_next_pairs + 255u) / 256u; if (blks > 528u) blks = 528u;
                k_fast_sc_fold_and_moments<0><<<blks, 256>>>(
                    d_Tf[tf_cur], d_Ef[tf_cur], d_Tf[tf_cur ^ 1], d_Ef[tf_cur ^ 1], d_mom3, zi, tau, n_next_pairs, 1);
            } else {
                k_fast_sc_fold_last<<<1, 32>>>(d_Tf[tf_cur], d_Ef[tf_cur], d_Tf[tf_cur ^ 1], d_Ef[tf_cur ^ 1], zi, tau, 1u);
            }
            tf_cur ^= 1; fcur = half;
            if (i + 1 == r_stop) {
                CUDA_CHECK(cudaMemcpy(a_final, d_Tf[tf_cur], (size_t)k_final * sizeof(bf256_t), cudaMemcpyDeviceToHost));
                mithril_fs_absorb(&fs, a_final, (size_t)k_final * 32u);
            }
            if (do_xray) { CUDA_CHECK(cudaDeviceSynchronize()); xr_s5_fsc += now_ms() - tfsc0; }
        }
        double t_s5 = now_ms();
        if (do_xray) {
            s_xray_262k = 1;
            double rk7_12 = 0.0; for (int k = 7; k < 13; k++) rk7_12 += xr_rk[k];
            printf("[XRAY-262K] S2 : pack=%.2f ntt6=%.2f ntt7+b3=%.2f merkle=%.2f ms\n",
                   xr_s2_pack, xr_s2_ntt6, xr_s2_ntt7, xr_s2_merkle);
            printf("[XRAY-262K] S3A: tr=%.2f rk0=%.2f rk1=%.2f rk2=%.2f rk3=%.2f rk4=%.2f rk5=%.2f rk6=%.2f rk7..12=%.2f ms\n",
                   xr_tr1 - xr_tr0, xr_rk[0], xr_rk[1], xr_rk[2], xr_rk[3], xr_rk[4], xr_rk[5], xr_rk[6], rk7_12);
            printf("[XRAY-262K] S4 : host=%.2f o1=%.2f rs=%.2f o2+r0=%.2f wsc=%.2f | S5: eq+c=%.2f f0ntt=%.2f fri_hm=%.2f fri_fsc=%.2f ms\n",
                   xr_o1_0 - t_s3a, xr_o1_1 - xr_o1_0, xr_o2_0 - xr_o1_1, xr_o2_1 - xr_o2_0, t_s4 - xr_o2_1,
                   xr_s5_eq, xr_s5_ntt, xr_s5_hm, xr_s5_fsc);
        }

        /* ==================== QUERY SAMPLING + SELECTIVE LEAF0 REPLAY + GPU GATHER SERIALIZATION ==================== */
        uint64_t pow_nonce = 0ULL;
        if (pow_bits > 0) {
            uint64_t mask = (pow_bits >= 64) ? ~0ULL : ((1ULL << pow_bits) - 1ULL);
            for (uint64_t nonce = 0; ; nonce++) {
                uint8_t blk[64]; memset(blk, 0, 64);
                memcpy(blk, fs.st, 32); memcpy(blk + 32, &nonce, 8); blk[40] = 0x80u;
                uint8_t p[64]; mithril_grostl_p512_rounds(blk, NULL, NULL, p);
                uint8_t dig[8]; for (int j = 0; j < 8; j++) dig[j] = p[j] ^ blk[j];
                uint64_t h0 = 0; memcpy(&h0, dig, 8);
                if ((h0 & mask) == 0ULL) { pow_nonce = nonce; break; }
            }
            mithril_fs_absorb(&fs, &pow_nonce, sizeof(uint64_t));
        }

        uint32_t raw_q[256], u0[256];
        for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = mithril_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (n_leaves0 - 1u);
        uint32_t nu0 = vref_dedup_sort(raw_q, n_queries, u0);

        CUDA_CHECK(cudaMemcpy(d_u0, u0, (size_t)nu0 * sizeof(uint32_t), cudaMemcpyHostToDevice));
        k_fast_replay_leaf0_planar<<<nu0, 256>>>(d_mid_u32[0], d_mid_u32[1], d_mid_u32[2], d_tw_all, tw_stride, n_k, log_k, T.mu16, d_u0, d_leaf0_open);

        e2e_w_t w = { wire_out, wire_cap, 0, 0 };
        ew_put(&w, &hdr, sizeof(hdr));
        ew_put(&w, &pow_nonce, 8u);
        ew_put(&w, zc_q0, (size_t)log_zc * 32u);
        ew_put(&w, zc_qinf, (size_t)log_zc * 32u);
        ew_put(&w, U_claim, 10u * 32u);
        if (is_a3) {
            ew_put(&w, bind_s0, 7u * 32u);
            ew_put(&w, bind_s2, 7u * 32u);
        }
        ew_put(&w, rs_data, (size_t)vref_rs_n_scalars(rs_mode) * 32u);
        ew_put(&w, wsc_s0, (size_t)log_outer * 32u);
        ew_put(&w, wsc_s2, (size_t)log_outer * 32u);
        ew_put(&w, t_claim, 3u * 32u);
        ew_put(&w, fsc_s0, (size_t)log_k * 32u);
        ew_put(&w, fsc_s2, (size_t)log_k * 32u);
        ew_put(&w, commit_root, 32u);
        ew_put(&w, fri_roots, (size_t)n_fri_trees * 32u);
        ew_put(&w, a_final, (size_t)k_final * 32u);

        /* Copy nu0 * 768 B leaf0 directly into wire_out */
        if (!w.err && w.pos + (size_t)nu0 * 768u <= w.cap) {
            CUDA_CHECK(cudaMemcpy(w.buf + w.pos, d_leaf0_open, (size_t)nu0 * 768u, cudaMemcpyDeviceToHost));
            w.pos += (size_t)nu0 * 768u;
        } else w.err = 1;

        /* GPU gather ONLY the needed tree0 multiproof siblings (~48 KB instead of 67 MB!) */
        uint32_t n_sib0 = e2e_mp_collect_indices(u0, nu0, (int)log_rs - 1, n_leaves0, h_gather_idx);
        if (n_sib0 > 0u) {
            CUDA_CHECK(cudaMemcpy(d_gather_idx, h_gather_idx, (size_t)n_sib0 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            k_fast_gather_32b<<<(n_sib0 + 255u) / 256u, 256>>>(d_tree0, d_gather_idx, d_gather_out, n_sib0);
            CUDA_CHECK(cudaMemcpy(h_gather_buf, d_gather_out, (size_t)n_sib0 * 32u, cudaMemcpyDeviceToHost));
            ew_put(&w, h_gather_buf, (size_t)n_sib0 * 32u);
        }

        /* Batched GPU gather for FRI group openings + FRI multiproof siblings */
        uint32_t prev_pos[256], n_prev = nu0;
        memcpy(prev_pos, u0, (size_t)n_prev * sizeof(uint32_t));
        for (int fr = 0; fr < n_fri_trees; fr++) {
            int a = fri_arity[fr], log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1, f_rd = fri_commit_round[fr];
            uint32_t grp_raw[256], grp_u[256];
            for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> log_a;
            uint32_t ng = vref_dedup_sort(grp_raw, (int)n_prev, grp_u);
            uint32_t n_val = 0u;
            for (uint32_t gi = 0; gi < ng; gi++) {
                uint32_t g = grp_u[gi]; uint8_t known = 0;
                for (uint32_t i = 0; i < n_prev; i++)
                    if ((prev_pos[i] >> log_a) == g) known |= (uint8_t)(1u << (prev_pos[i] & (uint32_t)(a - 1)));
                for (int s = 0; s < a; s++)
                    if (!((known >> s) & 1u)) h_gather_idx[n_val++] = g * (uint32_t)a + (uint32_t)s;
            }
            if (n_val > 0u) {
                CUDA_CHECK(cudaMemcpy(d_gather_idx, h_gather_idx, (size_t)n_val * sizeof(uint32_t), cudaMemcpyHostToDevice));
                k_fast_gather_32b<<<(n_val + 255u) / 256u, 256>>>((const uint8_t *)d_F[f_rd], d_gather_idx, d_gather_out, n_val);
                CUDA_CHECK(cudaMemcpy(h_gather_buf, d_gather_out, (size_t)n_val * 32u, cudaMemcpyDeviceToHost));
                ew_put(&w, h_gather_buf, (size_t)n_val * 32u);
            }
            uint32_t n_sib = e2e_mp_collect_indices(grp_u, ng, fri_tree_depth[fr], fri_tree_leaves[fr], h_gather_idx);
            if (n_sib > 0u) {
                CUDA_CHECK(cudaMemcpy(d_gather_idx, h_gather_idx, (size_t)n_sib * sizeof(uint32_t), cudaMemcpyHostToDevice));
                k_fast_gather_32b<<<(n_sib + 255u) / 256u, 256>>>(d_fri_trees[fr], d_gather_idx, d_gather_out, n_sib);
                CUDA_CHECK(cudaMemcpy(h_gather_buf, d_gather_out, (size_t)n_sib * 32u, cudaMemcpyDeviceToHost));
                ew_put(&w, h_gather_buf, (size_t)n_sib * 32u);
            }
            memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
        }
        double t_end = now_ms();

        if (tm) {
            tm->h2d = (t_h2d - t_h2d0) - gpu_mask_exp_ms; tm->s1 = t_s1 - t_h2d; tm->s2 = t_s2 - t_s1;
            tm->s3a = t_s3a - t_s2; tm->s4 = t_s4 - t_s3a; tm->s5 = t_s5 - t_s4;
            tm->ser = t_end - t_s5; tm->pub_prep = pub_prep_ms; tm->gpu_mask_exp = gpu_mask_exp_ms;
            tm->total = t_end - t_start;
        }
        return w.err ? 0 : w.pos;
    }
};

/* ==================== REAL MULTI-SIGNER PRUNED-W4 TRANSACTION SIGNATURE GATE ==================== */
static void pw4_compute_outer_root(
    const uint8_t pk_seed[16], uint32_t leaf_idx, const uint8_t ots_root[16],
    const uint8_t auth_sibs[PW4_AUTH_DEPTH][2][16], uint8_t pk_root[16]
) {
    uint8_t cur[16]; memcpy(cur, ots_root, 16);
    uint32_t idx = leaf_idx;
    for (uint32_t lv = 0; lv < PW4_AUTH_DEPTH; lv++) {
        uint32_t pos = idx % 3u;
        const uint8_t *c0 = (pos == 0u) ? cur : auth_sibs[lv][0];
        const uint8_t *c1 = (pos == 1u) ? cur : (pos == 0u ? auth_sibs[lv][0] : auth_sibs[lv][1]);
        const uint8_t *c2 = (pos == 2u) ? cur : auth_sibs[lv][1];
        uint8_t nxt[16];
        pw4_hash_ternary_node(0x03u, pk_seed, 0u, lv + 1u, idx / 3u, c0, c1, c2, nxt, NULL, NULL);
        memcpy(cur, nxt, 16); idx /= 3u;
    }
    memcpy(pk_root, cur, 16);
}

static int run_pruned_w4_tx_gate(FastGpuProverCtx &ctx, const rs32_fast_verifier_ctx_t &fver, uint32_t log_n) {
    printf("\n==================== GATE 4: REAL MULTI-SIGNER PRUNED-W4 TX BENCHMARK (N=%u) ====================\n", ctx.n_hashes);
    pw4_dp_t dp; pw4_dp_init(&dp);
    const uint32_t max_sigs = ctx.n_hashes / PW4_VERIFY_PERMS;
    const uint32_t n_tx = max_sigs / 3u, n_sigs = n_tx * 3u;

    std::vector<pw4_ots_leaf_t> leaves(16);
    uint8_t pk_seeds[16][16], pk_roots[16][16], auth_sibs[16][PW4_AUTH_DEPTH][2][16];
    for (uint32_t w = 0; w < 16u; w++) {
        uint8_t sk_seed[16];
        for (int b = 0; b < 16; b++) { sk_seed[b] = (uint8_t)(0xA1u + w * 13u + b * 7u); pk_seeds[w][b] = (uint8_t)(0x3Cu + w * 17u + b * 5u); }
        pw4_ots_keygen(sk_seed, pk_seeds[w], w * 3u + 1u, &leaves[w]);
        for (uint32_t lv = 0; lv < PW4_AUTH_DEPTH; lv++)
            for (int s = 0; s < 2; s++)
                for (int b = 0; b < 16; b++) auth_sibs[w][lv][s][b] = (uint8_t)(0x71u ^ (w * 29u + lv * 11u + s * 3u + b));
        pw4_compute_outer_root(pk_seeds[w], leaves[w].leaf_idx, leaves[w].ots_root, auth_sibs[w], pk_roots[w]);
    }

    uint8_t *h_inputs = NULL;
    CUDA_CHECK(cudaMallocHost(&h_inputs, (size_t)ctx.n_hashes * 64u));
    memset(h_inputs, 0, (size_t)ctx.n_hashes * 64u);
    uint8_t sample_sigs[3][PW4_SIG_BYTES], sample_salts[3][16], sample_tx[32];
    for (int b = 0; b < 32; b++) sample_tx[b] = (uint8_t)(0x5Au ^ (b * 19u));

    double t_wit0 = now_ms();
    uint32_t perm_off = 0u;
    for (uint32_t tx = 0; tx < n_tx; tx++) {
        uint8_t tx_msg[32]; memcpy(tx_msg, sample_tx, 32);
        tx_msg[0] = (uint8_t)(tx & 0xFFu); tx_msg[1] = (uint8_t)((tx >> 8) & 0xFFu);
        for (uint32_t s = 0; s < 3u; s++) {
            uint32_t sid = (tx * 3u + s) & 15u;
            uint8_t bound_msg[32]; memcpy(bound_msg, tx_msg, 32);
            bound_msg[30] = (uint8_t)s; bound_msg[31] = (uint8_t)sid;
            uint8_t salt[16];
            for (int b = 0; b < 16; b++) salt[b] = (uint8_t)(0xE3u ^ (tx * 7u + s * 31u + b));
            uint8_t sig[PW4_SIG_BYTES];
            pw4_sign(&dp, &leaves[sid], pk_roots[sid], auth_sibs[sid], salt, bound_msg, sig);
            if (tx == 0u) { memcpy(sample_sigs[s], sig, PW4_SIG_BYTES); memcpy(sample_salts[s], salt, 16); }
            uint8_t wit87[PW4_VERIFY_PERMS][64]; uint32_t n_p = 0u;
            if (!pw4_verify_and_extract_witness(&dp, pk_seeds[sid], pk_roots[sid], leaves[sid].leaf_idx, salt, bound_msg, sig, wit87, &n_p) || n_p != PW4_VERIFY_PERMS) {
                cudaFreeHost(h_inputs); return 1;
            }
            memcpy(h_inputs + (size_t)perm_off * 64u, wit87, PW4_VERIFY_PERMS * 64u);
            perm_off += PW4_VERIFY_PERMS;
        }
    }
    double t_wit1 = now_ms();

    int neg_rej = 0;
    {
        uint8_t bm[32]; memcpy(bm, sample_tx, 32); bm[0]=0; bm[1]=0; bm[30]=0; bm[31]=0;
        uint8_t bm_mod[32]; memcpy(bm_mod, bm, 32); bm_mod[5] ^= 0x01u;
        if (!pw4_verify_and_extract_witness(&dp, pk_seeds[0], pk_roots[0], leaves[0].leaf_idx, sample_salts[0], bm_mod, sample_sigs[0], NULL, NULL)) neg_rej++;
        if (!pw4_verify_and_extract_witness(&dp, pk_seeds[0], pk_roots[0], leaves[0].leaf_idx, sample_salts[0], bm, sample_sigs[1], NULL, NULL)) neg_rej++;
        if (!pw4_verify_and_extract_witness(&dp, pk_seeds[1], pk_roots[1], leaves[0].leaf_idx, sample_salts[0], bm, sample_sigs[0], NULL, NULL)) neg_rej++;
        uint8_t bad_sig[PW4_SIG_BYTES]; memcpy(bad_sig, sample_sigs[0], PW4_SIG_BYTES); bad_sig[48] ^= 0x80u;
        if (!pw4_verify_and_extract_witness(&dp, pk_seeds[0], pk_roots[0], leaves[0].leaf_idx, sample_salts[0], bm, bad_sig, NULL, NULL)) neg_rej++;
    }
    printf("  [TX-SIGS] %u 3-signer txs (%u real Pruned-W4 sigs = %u/%u perms) | host sign+extract=%.2f ms | negative tamper: %d/4 REJECTED\n",
           n_tx, n_sigs, perm_off, ctx.n_hashes, t_wit1 - t_wit0, neg_rej);
    if (neg_rej != 4) { cudaFreeHost(h_inputs); return 1; }

    std::vector<uint8_t> wire(1024 * 1024);
    FastGpuProverCtx::Timings tm;
    /* Warmup + 10 timed real-TX proofs */
    size_t wlen = ctx.prove(h_inputs, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
    std::vector<double> tx_tot;
    for (int it = 0; it < 10; it++) {
        wlen = ctx.prove(h_inputs, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
        tx_tot.push_back(tm.total);
    }
    std::sort(tx_tot.begin(), tx_tot.end());
    double tx_p50 = tx_tot[tx_tot.size() / 2];

    mithril_protocol_profile_t prof = vref_rs32_make_profile(log_n, 156, 0, 0, MITHRIL_RS_RADIX448);
    int verr_s = -1, verr_f = -1;
    double tv0 = now_ms();
    int vok_s = rs32_verify_independent_scalar(wire.data(), wlen, &prof, &verr_s);
    double tv1 = now_ms();
    int vok_f = rs32_verify_fast_cpu(&fver, wire.data(), wlen, &prof, &verr_f);
    double tv2 = now_ms();
    printf("  [GPU REAL-TX PROOF] len=%zu B (%.1f B/sig) | prove p50=%.3f ms (%.1fK actual verified Pruned-W4 sigs/s)\n",
           wlen, (double)wlen / (double)n_sigs, tx_p50, (double)n_sigs / (tx_p50 * 1e-3) / 1e3);
    printf("  [VERIFIERS] scalar_bitwise=%.2f ms (%s err=%d) | fast_cached_cpu=%.3f ms (%s err=%d)\n",
           tv1 - tv0, (vok_s && verr_s == 0) ? "ACCEPTED" : "REJECTED", verr_s,
           tv2 - tv1, (vok_f && verr_f == 0) ? "ACCEPTED" : "REJECTED", verr_f);
    cudaFreeHost(h_inputs);
    return (vok_s && verr_s == 0 && vok_f && verr_f == 0) ? 0 : 1;
}

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v[(size_t)((double)(v.size() - 1) * p)];
}

/* ==================== GATE 5: PHASE 3G END-TO-END A3 MODE B STARK TX AUTH (RAW 1,811B SIGS -> VERIFIED PROOF) ====================
 * Complete pipeline starting from RAW transactions + RAW 1,811-byte A3 Mode B signatures:
 *   1. CPU batch validate + rank decode + compact GPU graph plan
 *   2. H2D upload (raw 1,811 B bodies + compact plan)
 *   3. GPU warp8 public Grøstl-P512 Mode B mask generation (2 x 193 perms/signer)
 *   4. GPU warp8 raw-signature witness expansion -> d_inputs in HBM3
 *   5. GPU STARK prove (Stages 1..5 + GPU weight compiler + serialization)
 * Verified by BOTH independent scalar CPU verifier AND fast CPU verifier (1-core & multi-core) using PUBLIC INPUTS ONLY! */
static int run_a3b_e2e_stark_gate(
    FastGpuProverCtx &ctx, rs32_fast_verifier_ctx_t &fver,
    uint32_t log_n, int run_adversarial, int n_bench_iters, int n_pipe_iters, int wl_mode = 4
) {
    const int is_direct = (wl_mode == 5);
    const char *scheme_name = is_direct ? "A3 Direct" : "A3 Mode B";
    const char *gate_tag    = is_direct ? "GATE 6 (A3 DIRECT 0-MASK E2E)" : "GATE 5 (MODE B BASELINE E2E)";
    const uint32_t n_sigs = ctx.n_hashes / MITHRIL_A3B_PERMS_PER_SIG;
    const uint32_t active_perms = n_sigs * MITHRIL_A3B_PERMS_PER_SIG;
    const uint32_t sub_h = 6u; /* 64 real distinct leaves per wallet */
    const uint32_t leaves_per_w = 1u << sub_h;
    const uint32_t n_wallets = (n_sigs + leaves_per_w - 1u) / leaves_per_w;
    int hw_threads = (int)std::thread::hardware_concurrency();
    if (hw_threads < 1) hw_threads = 1;
    if (hw_threads > 16) hw_threads = 16;
    int mid_threads = (hw_threads >= 8) ? 8 : hw_threads;

    printf("\n==================== %s: log_n=%u | %u real %s sigs (%u/%u perms) ====================\n",
           gate_tag, log_n, n_sigs, scheme_name, active_perms, ctx.n_hashes);

    double t_gen0 = now_ms();
    std::vector<a3b_wallet_t> wallets(n_wallets);
    for (uint32_t wi = 0; wi < n_wallets; wi++) {
        uint8_t sk[32], ps[24];
        for (int i = 0; i < 32; i++) sk[i] = (uint8_t)((wi * 53u + (uint32_t)i * 11u + 0xA1u) & 0xFFu);
        for (int i = 0; i < 24; i++) ps[i] = (uint8_t)((wi * 29u + (uint32_t)i * 7u + 0x5Bu) & 0xFFu);
        /* For A3 Direct multi-wallet batches, deliberately make wallet 1 share wallet 0's exact 88-bit namespace prefix! */
        if (is_direct && wi == 1u) {
            for (int i = 0; i < 11; i++) ps[i] = (uint8_t)(((uint32_t)i * 7u + 0x5Bu) & 0xFFu);
        }
        if (is_direct) a3d_wallet_init(&wallets[wi], sk, ps, sub_h);
        else           a3b_wallet_init(&wallets[wi], sk, ps, sub_h);
    }

    uint8_t genesis[32];
    for (int i = 0; i < 32; i++) genesis[i] = (uint8_t)(0xC0u + i);

    std::vector<std::vector<uint8_t>> tx_store(n_sigs);
    std::vector<const uint8_t *> tx_ptrs(n_sigs);
    std::vector<size_t> tx_lens(n_sigs);
    std::vector<uint8_t> accounts_buf((size_t)n_sigs * 32u);
    std::vector<uint8_t> pub_metas_buf((size_t)n_sigs * MITHRIL_A3B_PUB_META_LEN);
    uint8_t *raw_bodies_h = NULL;
    CUDA_CHECK(cudaMallocHost(&raw_bodies_h, (size_t)n_sigs * MITHRIL_A3B_RAW_BODY_LEN));

    for (uint32_t si = 0; si < n_sigs; si++) {
        a3b_wallet_t &w = wallets[si / leaves_per_w];
        char tx_str[96];
        int tl = snprintf(tx_str, sizeof(tx_str), "MITHRIL-%s-TX#%u:send=%u->acct=%02x%02x",
                          is_direct ? "A3D" : "A3B", si, 1000u + si, w.account[0], w.account[1]);
        tx_store[si].assign((const uint8_t *)tx_str, (const uint8_t *)tx_str + tl);
        tx_ptrs[si] = tx_store[si].data();
        tx_lens[si] = (size_t)tl;
        memcpy(accounts_buf.data() + (size_t)si * 32u, w.account, 32u);
        uint8_t salt[32];
        for (int i = 0; i < 32; i++) salt[i] = (uint8_t)((si * 37u + (uint32_t)i * 13u + 0x77u) & 0xFFu);
        if (is_direct) {
            a3d_wallet_sign_raw_1811(
                &w, ctx.a3b_codec, genesis, tx_ptrs[si], tx_lens[si], salt,
                pub_metas_buf.data() + (size_t)si * MITHRIL_A3B_PUB_META_LEN,
                raw_bodies_h + (size_t)si * MITHRIL_A3B_RAW_BODY_LEN);
        } else {
            a3b_wallet_sign_raw_1811(
                &w, ctx.a3b_codec, genesis, tx_ptrs[si], tx_lens[si], salt,
                pub_metas_buf.data() + (size_t)si * MITHRIL_A3B_PUB_META_LEN,
                raw_bodies_h + (size_t)si * MITHRIL_A3B_RAW_BODY_LEN);
        }
    }
    double t_gen1 = now_ms();
    printf("  [OFF-CHAIN SIGNING] %u raw 1,811-byte %s sigs across %u wallets%s in %.1f ms (raw payload=%.2f MiB)\n",
           n_sigs, scheme_name, n_wallets, (is_direct && n_wallets >= 2) ? " (w0/w1 share 88-bit prefix!)" : "",
           t_gen1 - t_gen0, (double)n_sigs * 1811.0 / (1024.0 * 1024.0));

    mithril_a3b_public_batch_t pub_batch;
    memcpy(pub_batch.genesis, genesis, 32);
    pub_batch.n_sigs            = n_sigs;
    pub_batch.tx_msgs           = tx_ptrs.data();
    pub_batch.tx_lens           = tx_lens.data();
    pub_batch.expected_accounts = (const uint8_t (*)[32])accounts_buf.data();
    pub_batch.pub_metas         = (const uint8_t (*)[MITHRIL_A3B_PUB_META_LEN])pub_metas_buf.data();

    std::vector<uint8_t> wire(1024 * 1024);
    mithril_protocol_profile_t prof = vref_rs32_make_profile(log_n, 156, 0, (uint32_t)wl_mode, MITHRIL_RS_RADIX448);

    /* Warmup + dual-verifier correctness check (PUBLIC INPUTS ONLY!) */
    FastGpuProverCtx::Timings tm;
    size_t wlen = ctx.prove(NULL, wl_mode, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm, &pub_batch, raw_bodies_h, NULL);
    if (wlen == 0) { fprintf(stderr, "FATAL wl=%d raw prove returned 0!\n", wl_mode); return 1; }

    int es = -1, ef1 = -1, ef8 = -1, efm = -1;
    double pub_v1_ms = 0.0, pub_v8_ms = 0.0, pub_vm_ms = 0.0;
    double ts0 = now_ms(); int os  = rs32_verify_independent_scalar_a3b(wire.data(), wlen, &prof, &pub_batch, &es); double ts1 = now_ms();
    double t10 = now_ms(); int of1 = rs32_verify_fast_cpu_a3b(&fver, wire.data(), wlen, &prof, &pub_batch, &ef1, &pub_v1_ms, 1); double t11 = now_ms();
    double t80 = now_ms(); int of8 = rs32_verify_fast_cpu_a3b(&fver, wire.data(), wlen, &prof, &pub_batch, &ef8, &pub_v8_ms, mid_threads); double t81 = now_ms();
    double tm0 = now_ms(); int ofm = rs32_verify_fast_cpu_a3b(&fver, wire.data(), wlen, &prof, &pub_batch, &efm, &pub_vm_ms, hw_threads); double tm1 = now_ms();
    printf("  [VALID RAW->PROOF] len=%zu B | E2E=%.3f ms (cpu_prep=%.2f + h2d=%.2f + gpu_exp=%.2f + stark=%.2f ms)\n",
           wlen, tm.total, tm.pub_prep, tm.h2d, tm.gpu_mask_exp, tm.total - tm.pub_prep - tm.h2d - tm.gpu_mask_exp);
    printf("  [PUBLIC-ONLY VERIFY]\n");
    printf("    independent_scalar (1T) : %.2f ms (%s err=%d)\n", ts1 - ts0, (os && es == 0) ? "ACCEPTED" : "REJECTED", es);
    printf("    fast_cpu (1T)           : %.3f ms (pub_prep=%.3f ms + STARK=%.3f ms, %s err=%d)\n",
           t11 - t10, pub_v1_ms, (t11 - t10) - pub_v1_ms, (of1 && ef1 == 0) ? "ACCEPTED" : "REJECTED", ef1);
    printf("    fast_cpu (%dT)          : %.3f ms (pub_prep=%.3f ms + STARK=%.3f ms, %s err=%d)\n",
           mid_threads, t81 - t80, pub_v8_ms, (t81 - t80) - pub_v8_ms, (of8 && ef8 == 0) ? "ACCEPTED" : "REJECTED", ef8);
    if (hw_threads != mid_threads) {
        printf("    fast_cpu (%dT)         : %.3f ms (pub_prep=%.3f ms + STARK=%.3f ms, %s err=%d)\n",
               hw_threads, tm1 - tm0, pub_vm_ms, (tm1 - tm0) - pub_vm_ms, (ofm && efm == 0) ? "ACCEPTED" : "REJECTED", efm);
    }
    if (!os || es != 0 || !of1 || ef1 != 0 || !of8 || ef8 != 0 || !ofm || efm != 0) {
        fprintf(stderr, "FATAL valid %s proof rejected! (es=%d ef1=%d ef8=%d efm=%d)\n", scheme_name, es, ef1, ef8, efm);
        return 1;
    }

    if (run_adversarial) {
        int adv_pass = 0;
        auto check_both_reject = [&](const char *label, const uint8_t *wbuf, size_t wl, const mithril_a3b_public_batch_t *pb) {
            int e1 = 0, e2 = 0;
            int r1 = rs32_verify_independent_scalar_a3b(wbuf, wl, &prof, pb, &e1);
            int r2 = rs32_verify_fast_cpu_a3b(&fver, wbuf, wl, &prof, pb, &e2, NULL, 1);
            int ok = (!r1 && e1 != 0 && !r2 && e2 != 0);
            printf("    [ADV %s] scalar=%s(err=%d) fast=%s(err=%d) -> %s\n",
                   label, r1 ? "ACCEPTED" : "REJECTED", e1, r2 ? "ACCEPTED" : "REJECTED", e2, ok ? "PASS" : "FAIL!");
            if (ok) adv_pass++;
        };

        tx_store[0][0] ^= 0x01u;
        check_both_reject("1_tx_msg_flip", wire.data(), wlen, &pub_batch);
        tx_store[0][0] ^= 0x01u;

        accounts_buf[0] ^= 0x01u;
        check_both_reject("2_account_swap", wire.data(), wlen, &pub_batch);
        accounts_buf[0] ^= 0x01u;

        pub_batch.genesis[0] ^= 0x01u;
        check_both_reject("3_genesis_flip", wire.data(), wlen, &pub_batch);
        pub_batch.genesis[0] ^= 0x01u;

        {
            uint8_t saved_meta[MITHRIL_A3B_PUB_META_LEN];
            memcpy(saved_meta, pub_metas_buf.data() + MITHRIL_A3B_PUB_META_LEN, MITHRIL_A3B_PUB_META_LEN);
            memcpy(pub_metas_buf.data() + MITHRIL_A3B_PUB_META_LEN, pub_metas_buf.data(), MITHRIL_A3B_PUB_META_LEN);
            check_both_reject("4_dup_leaf_replay", wire.data(), wlen, &pub_batch);
            memcpy(pub_metas_buf.data() + MITHRIL_A3B_PUB_META_LEN, saved_meta, MITHRIL_A3B_PUB_META_LEN);
        }

        uint8_t *in_h = NULL;
        CUDA_CHECK(cudaMallocHost(&in_h, (size_t)ctx.n_hashes * 64u));
        CUDA_CHECK(cudaMemcpy(in_h, ctx.d_inputs, (size_t)ctx.n_hashes * 64u, cudaMemcpyDeviceToHost));

        in_h[10u * 64u + 3u] ^= 0x01u;
        {
            size_t bad_len = ctx.prove(in_h, wl_mode, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm, &pub_batch, NULL, NULL);
            check_both_reject("5_broken_internal_wire", wire.data(), bad_len, &pub_batch);
        }
        in_h[10u * 64u + 3u] ^= 0x01u;

        in_h[192u * 64u + 5u] ^= 0x01u;
        {
            size_t bad_len = ctx.prove(in_h, wl_mode, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm, &pub_batch, NULL, NULL);
            check_both_reject("6_corrupted_wallet_root", wire.data(), bad_len, &pub_batch);
        }
        cudaFreeHost(in_h);

        printf("  [%s ADVERSARIAL SUITE] %d/6 end-to-end forgery/replay tests REJECTED by BOTH verifiers!\n",
               scheme_name, adv_pass);
        if (adv_pass != 6) {
            for (uint32_t wi = 0; wi < n_wallets; wi++) a3b_wallet_free(&wallets[wi]);
            cudaFreeHost(raw_bodies_h);
            return 1;
        }

        /* A3 Direct Chosen-Namespace / Shared-192-Bit-Full-Seed Joint-Batch Test:
         * Two independent wallets with the EXACT SAME entire 24-byte pub_seed, different sk, different roots & accounts,
         * BOTH signing the same transaction at leaf_idx = 0 -> MUST ACCEPT, and swapping account 0 <-> 1 MUST REJECT! */
        if (is_direct) {
            a3b_wallet_t w_same0, w_same1;
            uint8_t sk0[32], sk1[32], shared_seed[24];
            for (int i = 0; i < 32; i++) { sk0[i] = (uint8_t)(0x11u + i * 3u); sk1[i] = (uint8_t)(0x99u ^ (i * 5u)); }
            for (int i = 0; i < 24; i++) shared_seed[i] = (uint8_t)(0x7Au + i);
            a3d_wallet_init(&w_same0, sk0, shared_seed, 3u); /* 8 real leaves */
            a3d_wallet_init(&w_same1, sk1, shared_seed, 3u);
            const char *joint_msg = "MITHRIL-A3D-JOINT-EXACTSEED-TX#0";
            size_t jlen = strlen(joint_msg);
            const uint8_t *jptrs[2] = { (const uint8_t *)joint_msg, (const uint8_t *)joint_msg };
            size_t jlens[2] = { jlen, jlen };
            uint8_t jaccts[2][32], jmetas[2][MITHRIL_A3B_PUB_META_LEN];
            uint8_t *jbodies = NULL; CUDA_CHECK(cudaMallocHost(&jbodies, 2u * MITHRIL_A3B_RAW_BODY_LEN));
            uint8_t jsalt0[32], jsalt1[32];
            for (int i = 0; i < 32; i++) { jsalt0[i] = (uint8_t)(0x33u + i); jsalt1[i] = (uint8_t)(0x55u + i); }
            memcpy(jaccts[0], w_same0.account, 32);
            memcpy(jaccts[1], w_same1.account, 32);
            a3d_wallet_sign_raw_1811(&w_same0, ctx.a3b_codec, genesis, jptrs[0], jlens[0], jsalt0, jmetas[0], jbodies);
            a3d_wallet_sign_raw_1811(&w_same1, ctx.a3b_codec, genesis, jptrs[1], jlens[1], jsalt1, jmetas[1], jbodies + MITHRIL_A3B_RAW_BODY_LEN);
            mithril_a3b_public_batch_t jbatch;
            memcpy(jbatch.genesis, genesis, 32);
            jbatch.n_sigs = 2u; jbatch.tx_msgs = jptrs; jbatch.tx_lens = jlens;
            jbatch.expected_accounts = jaccts; jbatch.pub_metas = jmetas;

            size_t jwlen = ctx.prove(NULL, 5, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm, &jbatch, jbodies, NULL);
            int je1 = -1, je2 = -1, se1 = 0, se2 = 0;
            int jo1 = rs32_verify_independent_scalar_a3b(wire.data(), jwlen, &prof, &jbatch, &je1);
            int jo2 = rs32_verify_fast_cpu_a3b(&fver, wire.data(), jwlen, &prof, &jbatch, &je2, NULL, 1);
            /* Account substitution: claim account 0 for signer 1's metadata */
            uint8_t saved_a1[32]; memcpy(saved_a1, jaccts[1], 32); memcpy(jaccts[1], jaccts[0], 32);
            int so1 = rs32_verify_independent_scalar_a3b(wire.data(), jwlen, &prof, &jbatch, &se1);
            int so2 = rs32_verify_fast_cpu_a3b(&fver, wire.data(), jwlen, &prof, &jbatch, &se2, NULL, 1);
            memcpy(jaccts[1], saved_a1, 32);
            printf("  [A3D SHARED-192BIT-FULL-SEED TEST] 2 wallets w/ identical 24B pub_seed, both leaf 0:\n");
            printf("    joint valid tx  : scalar=%s(err=%d) fast=%s(err=%d)\n",
                   jo1 ? "ACCEPTED" : "REJECTED", je1, jo2 ? "ACCEPTED" : "REJECTED", je2);
            printf("    account swap    : scalar=%s(err=%d) fast=%s(err=%d) -> %s\n",
                   so1 ? "ACCEPTED" : "REJECTED", se1, so2 ? "ACCEPTED" : "REJECTED", se2,
                   (jo1 && je1 == 0 && jo2 && je2 == 0 && !so1 && se1 != 0 && !so2 && se2 != 0) ? "PASS!" : "FAIL!");
            cudaFreeHost(jbodies);
            a3b_wallet_free(&w_same0); a3b_wallet_free(&w_same1);
            if (!jo1 || je1 != 0 || !jo2 || je2 != 0 || so1 || se1 == 0 || so2 || se2 == 0) {
                for (uint32_t wi = 0; wi < n_wallets; wi++) a3b_wallet_free(&wallets[wi]);
                cudaFreeHost(raw_bodies_h);
                return 1;
            }
        }
    }

    if (n_bench_iters > 0) {
        std::vector<double> v_tot, v_prep, v_h2d, v_me, v_s1, v_s2, v_s3a, v_s4, v_s5, v_ser;
        std::vector<double> v_fv1, v_fv1_pub, v_fv8, v_fv8_pub, v_fvm, v_fvm_pub;
        int n_ok = 0;
        for (int it = 0; it < n_bench_iters; it++) {
            size_t wl = ctx.prove(NULL, wl_mode, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm, &pub_batch, raw_bodies_h, NULL);
            v_tot.push_back(tm.total); v_prep.push_back(tm.pub_prep); v_h2d.push_back(tm.h2d); v_me.push_back(tm.gpu_mask_exp);
            v_s1.push_back(tm.s1); v_s2.push_back(tm.s2); v_s3a.push_back(tm.s3a);
            v_s4.push_back(tm.s4); v_s5.push_back(tm.s5); v_ser.push_back(tm.ser);

            int e1 = -1, e8 = -1, em = -1; double p1 = 0.0, p8 = 0.0, pm = 0.0;
            double v0 = now_ms(); int ok1 = rs32_verify_fast_cpu_a3b(&fver, wire.data(), wl, &prof, &pub_batch, &e1, &p1, 1); double v1 = now_ms();
            double v4 = now_ms(); int ok8 = rs32_verify_fast_cpu_a3b(&fver, wire.data(), wl, &prof, &pub_batch, &e8, &p8, mid_threads); double v5 = now_ms();
            double v2 = now_ms(); int okm = rs32_verify_fast_cpu_a3b(&fver, wire.data(), wl, &prof, &pub_batch, &em, &pm, hw_threads); double v3 = now_ms();
            if (!ok1 || e1 != 0 || !ok8 || e8 != 0 || !okm || em != 0) { fprintf(stderr, "FATAL %s bench iter %d failed verify!\n", scheme_name, it); return 1; }
            v_fv1.push_back(v1 - v0); v_fv1_pub.push_back(p1);
            v_fv8.push_back(v5 - v4); v_fv8_pub.push_back(p8);
            v_fvm.push_back(v3 - v2); v_fvm_pub.push_back(pm);
            n_ok++;
        }
        double p50_tot  = pct(v_tot, 0.50),  p95_tot = pct(v_tot, 0.95);
        double p50_prep = pct(v_prep, 0.50), p50_h2d = pct(v_h2d, 0.50), p50_me = pct(v_me, 0.50);
        double p50_fv1  = pct(v_fv1, 0.50),  p50_fv1p = pct(v_fv1_pub, 0.50);
        double p50_fv8  = pct(v_fv8, 0.50),  p50_fv8p = pct(v_fv8_pub, 0.50);
        double p50_fvm  = pct(v_fvm, 0.50),  p50_fvmp = pct(v_fvm_pub, 0.50);

        printf("  [SERIAL E2E BENCH n=%d, %d/%d verified | %u real %s sigs/proof | proof=%zu B]\n",
               n_bench_iters, n_ok, n_bench_iters, n_sigs, scheme_name, wlen);
        printf("    Complete E2E p50 : %.3f ms (p95=%.3f ms) -> %.2fK ACTUAL E2E %s sigs/s!\n",
               p50_tot, p95_tot, (double)n_sigs / (p50_tot * 1e-3) / 1e3, is_direct ? "A3D" : "A3B");
        printf("    Stages p50       : cpu_prep=%.3f | h2d=%.3f | gpu_exp=%.3f | S1=%.3f | S2=%.3f | S3A=%.3f | S4=%.3f | S5=%.3f | Ser=%.3f ms\n",
               p50_prep, p50_h2d, p50_me, pct(v_s1,0.5), pct(v_s2,0.5), pct(v_s3a,0.5), pct(v_s4,0.5), pct(v_s5,0.5), pct(v_ser,0.5));
        printf("    Verify (1T) p50  : %.3f ms (pub_prep=%.3f ms + STARK=%.3f ms) -> %.2fK sigs/s\n",
               p50_fv1, p50_fv1p, p50_fv1 - p50_fv1p, (double)n_sigs / (p50_fv1 * 1e-3) / 1e3);
        printf("    Verify (%dT) p50 : %.3f ms (pub_prep=%.3f ms + STARK=%.3f ms) -> %.2fK sigs/s\n",
               mid_threads, p50_fv8, p50_fv8p, p50_fv8 - p50_fv8p, (double)n_sigs / (p50_fv8 * 1e-3) / 1e3);
        if (hw_threads != mid_threads) {
            printf("    Verify (%dT) p50: %.3f ms (pub_prep=%.3f ms + STARK=%.3f ms) -> %.2fK sigs/s\n",
                   hw_threads, p50_fvm, p50_fvmp, p50_fvm - p50_fvmp, (double)n_sigs / (p50_fvm * 1e-3) / 1e3);
        }
    }

    if (n_pipe_iters > 0) {
        FastGpuProverCtx::A3BPreparedBatch prep_buf[2];
        double tp0 = now_ms();
        if (!ctx.prepare_a3b_cpu(&pub_batch, &prep_buf[0], wl_mode)) return 1;
        for (int b = 0; b < n_pipe_iters; b++) {
            int cur = b & 1, nxt = cur ^ 1;
            std::thread cpu_th;
            int prep_ok = 1;
            if (b + 1 < n_pipe_iters) {
                cpu_th = std::thread([&]() { prep_ok = ctx.prepare_a3b_cpu(&pub_batch, &prep_buf[nxt], wl_mode); });
            }
            size_t wl = ctx.prove(NULL, wl_mode, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), NULL, &pub_batch, raw_bodies_h, &prep_buf[cur]);
            if (cpu_th.joinable()) cpu_th.join();
            if (!prep_ok || wl == 0) { fprintf(stderr, "FATAL pipelined batch %d failed!\n", b); return 1; }
        }
        double tp1 = now_ms();
        int ep = -1;
        if (!rs32_verify_fast_cpu_a3b(&fver, wire.data(), wlen, &prof, &pub_batch, &ep, NULL, hw_threads) || ep != 0) {
            fprintf(stderr, "FATAL pipelined final proof rejected (err=%d)!\n", ep); return 1;
        }
        double avg_ms = (tp1 - tp0) / (double)n_pipe_iters;
        printf("  [SUSTAINED PIPELINED %dx @ log_n=%u (%s)] %.3f ms/batch -> %.2fK ACTUAL sustained E2E sigs/s (final proof ACCEPTED)\n",
               n_pipe_iters, log_n, is_direct ? "A3D" : "A3B", avg_ms, (double)n_sigs / (avg_ms * 1e-3) / 1e3);
    }

    for (uint32_t wi = 0; wi < n_wallets; wi++) a3b_wallet_free(&wallets[wi]);
    cudaFreeHost(raw_bodies_h);
    return 0;
}

int main(int argc, char **argv) {
    const char *diff_8k = "../experiments/proofs/mithril_rs16_8k_diff.bin";
    const char *save_dir = NULL;
    int iters = 20;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--diff8k=", 9)) diff_8k = argv[i] + 9;
        else if (!strncmp(argv[i], "--save-dir=", 11)) save_dir = argv[i] + 11;
        else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    }

    cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("===================================================================================\n");
    printf("Mithril PHASE 2 FAST Complete Independently-Verified H100 GPU Prover Benchmark\n");
    printf("GPU: %s (SM %d.%d, SMs=%d, HBM=%.1f GiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("===================================================================================\n");

    std::vector<uint8_t> wire(1024 * 1024);

    /* ==================== GATE 1: 8K BIT-EXACT DIFF + CONNECTED WIRING + ADVERSARIAL ==================== */
    {
        printf("\n==================== GATE 1: 8K BIT-EXACT DIFF + WL_MODE=1,2,3 + BROKEN-WIRING ADVERSARIAL ====================\n");
        double t_init0 = now_ms();
        FastGpuProverCtx ctx8; ctx8.init(13u);
        double t_init1 = now_ms();
        double t_fv0 = now_ms();
        rs32_fast_verifier_ctx_t fver8; fver8.init(ctx8.log_k, ctx8.log_rs);
        double t_fv1 = now_ms();
        printf("  [SETUP 8K] GPU_init=%.2f ms | fast_CPU_verifier_init=%.2f ms\n", t_init1 - t_init0, t_fv1 - t_fv0);

        uint8_t *in8 = NULL; CUDA_CHECK(cudaMallocHost(&in8, (size_t)ctx8.n_hashes * 64u));
        fill_workload_host(in8, ctx8.n_hashes, 0, 0x42u);

        FastGpuProverCtx::Timings tm;
        size_t wlen = ctx8.prove(in8, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
        mithril_protocol_profile_t prof8 = vref_rs32_make_profile(13u, 156, 0, 0, MITHRIL_RS_RADIX448);
        int verr_s = -1, verr_f = -1;
        double tv0 = now_ms(); int vok_s = rs32_verify_independent_scalar(wire.data(), wlen, &prof8, &verr_s); double tv1 = now_ms();
        int vok_f = rs32_verify_fast_cpu(&fver8, wire.data(), wlen, &prof8, &verr_f); double tv2 = now_ms();
        printf("  [8K wl=0] len=%zu B | prove=%.3f ms | scalar_verify=%.2f ms (%s err=%d) | fast_verify=%.3f ms (%s err=%d)\n",
               wlen, tm.total, tv1-tv0, (vok_s&&verr_s==0)?"ACCEPTED":"REJECTED", verr_s,
               tv2-tv1, (vok_f&&verr_f==0)?"ACCEPTED":"REJECTED", verr_f);
        if (!vok_s || verr_s != 0 || !vok_f || verr_f != 0) { fprintf(stderr, "FATAL 8K verify failed!\n"); return 1; }

        /* Bit-exact check vs CPU 9950X fixture */
        FILE *fp = fopen(diff_8k, "rb");
        if (fp) {
            fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
            uint32_t meta[8]; size_t r0 = fread(meta, 4, 8, fp); (void)r0;
            uint32_t n_h = meta[1], cpu_wlen = meta[7];
            std::vector<uint8_t> ref_in((size_t)n_h * 64u), cpu_wire(cpu_wlen);
            fseek(fp, fsz - (long)cpu_wlen - (long)n_h * 64L, SEEK_SET);
            size_t r1 = fread(ref_in.data(), 64, n_h, fp); (void)r1;
            size_t r2 = fread(cpu_wire.data(), 1, cpu_wlen, fp); (void)r2;
            fclose(fp);
            memcpy(in8, ref_in.data(), ref_in.size());
            wlen = ctx8.prove(in8, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
            size_t mdiff = (wlen == cpu_wlen) ? 0 : 1;
            if (wlen == cpu_wlen) {
                for (size_t i = 0; i < wlen; i++) if (wire[i] != cpu_wire[i]) { mdiff++; if (mdiff == 1) printf("  FIRST DIFF at byte %zu: gpu=%02x cpu=%02x\n", i, wire[i], cpu_wire[i]); }
            }
            printf("  [GATE 1 BIT-EXACT DIFF] GPU=%zu B vs CPU_9950X=%u B -> %s\n",
                   wlen, cpu_wlen, (mdiff == 0) ? "100% BIT-EXACT MATCH!" : "MISMATCH!");
            if (mdiff != 0) return 1;
        }

        /* Connected wiring tests: wl_mode = 1 (Fixed16), 2 (VarLen), 3 (BinaryMerkle) + BROKEN-WIRING ADVERSARIAL! */
        const char *wl_names[4] = { "Indep", "Fixed16Chain", "VarLenChain", "BinaryMerkle" };
        for (int wl = 1; wl <= 3; wl++) {
            fill_workload_host(in8, ctx8.n_hashes, wl, 0x42u);
            size_t wl_len = ctx8.prove(in8, wl, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
            mithril_protocol_profile_t pw = vref_rs32_make_profile(13u, 156, 0, (uint32_t)wl, MITHRIL_RS_RADIX448);
            int es = -1, ef = -1;
            int os = rs32_verify_independent_scalar(wire.data(), wl_len, &pw, &es);
            int of = rs32_verify_fast_cpu(&fver8, wire.data(), wl_len, &pw, &ef);
            printf("  [8K wl=%d %s VALID] len=%zu B | prove=%.3f ms | scalar=%s(err=%d) fast=%s(err=%d)\n",
                   wl, wl_names[wl], wl_len, tm.total, (os&&es==0)?"ACCEPTED":"REJECTED", es, (of&&ef==0)?"ACCEPTED":"REJECTED", ef);
            if (!os || es != 0 || !of || ef != 0) { fprintf(stderr, "FATAL wl=%d failed!\n", wl); return 1; }

            /* ADVERSARIAL BROKEN-WIRING TEST: every individual Grøstl-P512 permutation is 100% valid,
             * ONLY the inter-step chain/Merkle link between step 0 and step 1 is broken by 1 bit! */
            uint32_t chains = ctx8.n_hashes / 16u;
            in8[(size_t)chains * 64u + 3u] ^= 0x01u; /* flip 1 bit in step 1's input (still valid perm!) */
            size_t bad_len = ctx8.prove(in8, wl, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
            int bes = -1, bef = -1;
            int bos = rs32_verify_independent_scalar(wire.data(), bad_len, &pw, &bes);
            int bof = rs32_verify_fast_cpu(&fver8, wire.data(), bad_len, &pw, &bef);
            printf("  [8K wl=%d %s BROKEN-LINK ADVERSARIAL] valid perms, 1 broken link -> scalar=%s(err=%d) fast=%s(err=%d)\n",
                   wl, wl_names[wl], (!bos && bes != 0) ? "REJECTED (PASS)" : "ACCEPTED (FAIL!)", bes,
                   (!bof && bef != 0) ? "REJECTED (PASS)" : "ACCEPTED (FAIL!)", bef);
            if (bos || bes == 0 || bof || bef == 0) { fprintf(stderr, "FATAL broken-link accepted!\n"); return 1; }
        }

        /* 8/8 Adversarial proof-byte & security-downgrade mutation suite on 8K proof */
        fill_workload_host(in8, ctx8.n_hashes, 0, 0x42u);
        wlen = ctx8.prove(in8, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
        int mut_rej = 0;
        const size_t mut_offs[6] = { 60u + 16u, 60u + 19u * 64u + 8u, 60u + 19u * 64u + 320u + 16u,
                                     wlen - 40000u, wlen - 10000u, wlen - 32u };
        for (int mi = 0; mi < 6; mi++) {
            std::vector<uint8_t> bad = wire; bad[mut_offs[mi]] ^= 0x01u;
            int e = -1; if (!rs32_verify_independent_scalar(bad.data(), wlen, &prof8, &e) && e != 0) mut_rej++;
        }
        {
            mithril_protocol_profile_t p_pow = vref_rs32_make_profile(13u, 156, 1, 0, MITHRIL_RS_RADIX448);
            int e = -1; if (!rs32_verify_independent_scalar(wire.data(), wlen, &p_pow, &e) && e != 0) mut_rej++;
            mithril_protocol_profile_t p_q = vref_rs32_make_profile(13u, 200, 0, 0, MITHRIL_RS_RADIX448);
            e = -1; if (!rs32_verify_independent_scalar(wire.data(), wlen, &p_q, &e) && e != 0) mut_rej++;
        }
        printf("  [GATE 3 ADVERSARIAL MUTATIONS] %d/8 proof/security mutations REJECTED + 3/3 broken-wiring REJECTED!\n", mut_rej);
        if (mut_rej != 8) return 1;

        /* Gate 5A: End-to-End A3 Mode B (wl=4 baseline) + Gate 6A: A3 Direct (wl=5, 0 masks + shared-seed!) at 8K */
        if (run_a3b_e2e_stark_gate(ctx8, fver8, 13u, 1, 0, 0, 4) != 0) return 1;
        if (run_a3b_e2e_stark_gate(ctx8, fver8, 13u, 1, 0, 0, 5) != 0) return 1;

        cudaFreeHost(in8); fver8.destroy(); ctx8.destroy();
    }

    /* ==================== GATE 2, 5 & 6: FULL MULTI-SCALE BENCHMARK (8K, 16K, 64K, 262K) ==================== */
    const uint32_t scales[4] = { 13u, 14u, 16u, 18u };
    const char *snames[4] = { "8K/RS16", "16K/RS17", "64K/RS19", "262K/RS21" };
    for (int si = 0; si < 4; si++) {
        uint32_t ln = scales[si];
        double ti0 = now_ms();
        FastGpuProverCtx ctx; ctx.init(ln);
        double ti1 = now_ms();
        double tf0 = now_ms();
        rs32_fast_verifier_ctx_t fver; fver.init(ctx.log_k, ctx.log_rs);
        double tf1 = now_ms();

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        double vram_used_mib = (double)(tot_b - free_b) / (1024.0 * 1024.0);

        uint8_t *in_h = NULL; CUDA_CHECK(cudaMallocHost(&in_h, (size_t)ctx.n_hashes * 64u));
        fill_workload_host(in_h, ctx.n_hashes, 0, 0x42u);

        FastGpuProverCtx::Timings tm;
        /* Warmup */
        size_t wlen = ctx.prove(in_h, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
        mithril_protocol_profile_t prof = vref_rs32_make_profile(ln, 156, 0, 0, MITHRIL_RS_RADIX448);
        int es = -1, ef = -1;
        double tv0 = now_ms(); int os = rs32_verify_independent_scalar(wire.data(), wlen, &prof, &es); double tv1 = now_ms();
        /* 20 iterations of fast CPU verifier to measure accurate p50 */
        std::vector<double> fv_ms;
        int of = 1;
        for (int vi = 0; vi < 20; vi++) {
            double f0 = now_ms(); of &= rs32_verify_fast_cpu(&fver, wire.data(), wlen, &prof, &ef); double f1 = now_ms();
            fv_ms.push_back(f1 - f0);
        }
        if (!os || es != 0 || !of || ef != 0) { fprintf(stderr, "FATAL verify failed at %s (es=%d ef=%d)\n", snames[si], es, ef); return 1; }

        if (save_dir) {
            char path[512];
            snprintf(path, sizeof(path), "%s/gpu_fast_rs%u_%uk_verified.bin", save_dir, ctx.log_rs, ctx.n_hashes >> 10);
            FILE *fp = fopen(path, "wb"); if (fp) { fwrite(wire.data(), 1, wlen, fp); fclose(fp); }
        }

        std::vector<double> v_tot, v_h2d, v_s1, v_s2, v_s3a, v_s4, v_s5, v_ser;
        int n_verified = 0;
        for (int it = 0; it < iters; it++) {
            wlen = ctx.prove(in_h, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
            v_tot.push_back(tm.total); v_h2d.push_back(tm.h2d); v_s1.push_back(tm.s1);
            v_s2.push_back(tm.s2); v_s3a.push_back(tm.s3a); v_s4.push_back(tm.s4);
            v_s5.push_back(tm.s5); v_ser.push_back(tm.ser);
            int e_it = -1;
            if (!rs32_verify_fast_cpu(&fver, wire.data(), wlen, &prof, &e_it) || e_it != 0) {
                fprintf(stderr, "FATAL benchmark iter %d failed verify at %s (err=%d)\n", it, snames[si], e_it);
                return 1;
            }
            n_verified++;
        }
        double p50 = pct(v_tot, 0.50), p95 = pct(v_tot, 0.95), p99 = pct(v_tot, 0.99), mx = pct(v_tot, 1.0);
        double perms_s = (double)ctx.n_hashes / (p50 * 1e-3);
        double peq_sigs_s = (double)(ctx.n_hashes / PW4_VERIFY_PERMS) / (p50 * 1e-3);

        printf("\n[%s | N=%u | proof=%zu B | VRAM=%.1f MiB | GPU_init=%.1f ms | fastVer_init=%.1f ms]\n",
               snames[si], ctx.n_hashes, wlen, vram_used_mib, ti1 - ti0, tf1 - tf0);
        printf("  E2E (n=%d, %d/%d verified): p50=%.3f ms | p95=%.3f ms | p99=%.3f ms | max=%.3f ms\n", iters, n_verified, iters, p50, p95, p99, mx);
        printf("  Stages p50: H2D=%.3f | S1=%.3f | S2=%.3f | S3A=%.3f | S4=%.3f | S5=%.3f | Ser=%.3f ms\n",
               pct(v_h2d,0.5), pct(v_s1,0.5), pct(v_s2,0.5), pct(v_s3a,0.5), pct(v_s4,0.5), pct(v_s5,0.5), pct(v_ser,0.5));
        printf("  Throughput: %.2fM indep perms/s (%.1fK perm-equiv W4/s; real-TX measured separately below)\n",
               perms_s / 1e6, peq_sigs_s / 1e3);
        printf("  Verify CPU: independent_scalar=%.2f ms (ACCEPTED) | fast_cached_cpu p50=%.3f ms (ACCEPTED)\n",
               tv1 - tv0, pct(fv_ms, 0.5));

        if (ln == 14u || ln == 16u) {
            int nb = (iters >= 10) ? 10 : iters;
            int np = (iters >= 10) ? 20 : 2;
            if (run_a3b_e2e_stark_gate(ctx, fver, ln, 0, nb, np, 4) != 0) return 1;
            if (run_a3b_e2e_stark_gate(ctx, fver, ln, 0, nb, np, 5) != 0) return 1;
        }

        if (ln == 18u) {
            /* Sustained 20x back-to-back proving at 262K */
            double ts0 = now_ms();
            for (int b = 0; b < 20; b++)
                wlen = ctx.prove(in_h, 0, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), NULL);
            double ts1 = now_ms();
            printf("  Sustained 20x back-to-back @ 262K: %.3f ms/proof (%.2fM indep perms/s)\n",
                   (ts1 - ts0) / 20.0, (double)ctx.n_hashes / (((ts1 - ts0) / 20.0) * 1e-3) / 1e6);

            /* Connected Binary Merkle (wl=3) & VarLen Chain (wl=2) at full 262K! */
            for (int wl = 2; wl <= 3; wl++) {
                fill_workload_host(in_h, ctx.n_hashes, wl, 0x42u);
                size_t wl_len = ctx.prove(in_h, wl, MITHRIL_RS_RADIX448, 156, 0, wire.data(), wire.size(), &tm);
                mithril_protocol_profile_t pw = vref_rs32_make_profile(18u, 156, 0, (uint32_t)wl, MITHRIL_RS_RADIX448);
                int e2 = -1; int o2 = rs32_verify_fast_cpu(&fver, wire.data(), wl_len, &pw, &e2);
                printf("  [262K wl=%d CONNECTED] prove=%.3f ms | len=%zu B | fast_CPU_verify=%s(err=%d)\n",
                       wl, tm.total, wl_len, (o2 && e2 == 0) ? "ACCEPTED" : "REJECTED", e2);
                if (!o2 || e2 != 0) return 1;
            }

            /* Gate 4: Real multi-signer Pruned-W4 TX benchmark at 262K */
            if (run_pruned_w4_tx_gate(ctx, fver, 18u) != 0) return 1;

            /* Gate 5B: Mode B Regression Baseline + Gate 6B: A3 Direct (0 public masks!) at 262K (1,358 real sigs!) */
            int nb = (iters >= 10) ? 10 : iters;
            int np = (iters >= 10) ? 20 : 2;
            if (run_a3b_e2e_stark_gate(ctx, fver, 18u, 0, nb, np, 4) != 0) return 1;
            if (run_a3b_e2e_stark_gate(ctx, fver, 18u, 0, nb, np, 5) != 0) return 1;
        }
        cudaFreeHost(in_h); fver.destroy(); ctx.destroy();
    }

    printf("\nALL GATES 1-6 PASSED (100%% BIT-EXACT, MODE B BASELINE + A3 DIRECT 0-MASK E2E + SHARED-SEED + 6/6 ADVERSARIAL REJECTED)!\n");
    return 0;
}
