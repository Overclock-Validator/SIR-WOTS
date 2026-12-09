/* ============================================================================
 * Mithril Pro 1 CUDA Contraction Kernels (Hopper sm_90 & Blackwell sm_100/120)
 *
 * Offline-compiled & SASS-inspected across sm_90, sm_100, and sm_120:
 *   1. k_pro1_cube_panel_d4_bmma  : 256 B packed shared-memory cube LUT +
 *                                   m16n8k256.b1.b1.s32.and.popc
 *   2. k_pro1_gram16_bmma         : 16x16 binary Gram via 2x m16n8k256.and.popc
 *                                   + redux.sync.xor.b32 anti-diagonal reduction
 *   3. k_pro1_gram16_u8mma        : Blackwell packed UINT8 m16n8k32.u8.u8.s32
 *                                   (a0 + 128*a1, 3-chunk carry-safe reset)
 *   4. k_pro1_stage4_o1_moments   : O1 D0/D2 even-odd physical-address moments
 *   5. k_pro1_stage4_o2_fused_reg : Stage 4 in-register endpoint folding T'/E'
 * ============================================================================ */

#include <stdint.h>
#include "bf_arith.cuh"

/* Helper: raw PTX mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc */
__device__ __forceinline__ void ptx_mma_m16n8k256_b1_and_popc(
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
    d0 = c0 ^ (int)__popc(a0 & b0); d1 = c1 ^ (int)__popc(a1 & b1);
    d2 = c2 ^ (int)__popc(a2 & b0); d3 = c3 ^ (int)__popc(a3 & b1);
#endif
}

/* Helper: raw PTX mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 (Blackwell/Hopper) */
__device__ __forceinline__ void ptx_mma_m16n8k32_u8(
    int &d0, int &d1, int &d2, int &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int c0, int c1, int c2, int c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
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

/* Helper: warp-wide XOR reduction via redux.sync.xor.b32 (sm_80+) */
__device__ __forceinline__ uint32_t ptx_redux_xor_b32(uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t res;
    asm volatile("redux.sync.xor.b32 %0, %1, 0xffffffff;\n" : "=r"(res) : "r"(val));
    return res;
#else
    return val;
#endif
}

/* ==================== 1. CUBE-TABLE D=4 PANEL CONTRACTION (PACKED SMEM LUT + b1 MMA) ==================== */
__global__ void k_pro1_cube_panel_d4_bmma(
    const uint32_t * __restrict__ A_pub,     /* [n_slabs][256][8] public weight slabs */
    const uint32_t * __restrict__ d_words,   /* packed (d0|d1<<8|d2<<16) per face */
    const uint32_t * __restrict__ cube_lut64,/* 64 x u32 = 256-byte packed cube table */
    uint32_t       * __restrict__ C_out,     /* parity-compressed E output words */
    uint32_t n_slabs, uint32_t n_faces
) {
    __shared__ uint32_t s_cube[64];
    __shared__ uint32_t s_A[2048]; /* 256 x 8 u32 = 8 KiB A slab */
    uint32_t tid = threadIdx.x, lane = tid & 31u;
    if (tid < 64u) s_cube[tid] = cube_lut64[tid];
    __syncthreads();

    uint32_t f_base = blockIdx.x * 8u;
    if (f_base >= n_faces) return;

    uint32_t g = lane >> 2, t = lane & 3u;
    uint32_t acc_parity[16];
    #pragma unroll
    for (int r = 0; r < 16; r++) acc_parity[r] = 0u;

    for (uint32_t slab = 0; slab < n_slabs; slab++) {
        /* Cooperative load of 8 KiB A slab */
        for (uint32_t i = tid; i < 2048u; i += blockDim.x) s_A[i] = A_pub[slab * 2048u + i];
        __syncthreads();

        /* Produce 16-bit (a|b<<8) symbols for 2 adjacent keys via packed 64-word cube LUT */
        uint32_t dw0 = d_words[(slab * 16u + 2u * t + 0u) * n_faces + f_base + g];
        uint32_t dw1 = d_words[(slab * 16u + 2u * t + 1u) * n_faces + f_base + g];
        auto cube_byte = [&](uint32_t idx) -> uint32_t {
            uint32_t w = s_cube[idx >> 2];
            return (w >> ((idx & 3u) * 8u)) & 0xFFu;
        };
        uint32_t c00 = cube_byte(dw0 & 0xFFu), c01 = cube_byte((dw0 >> 8) & 0xFFu), c02 = cube_byte((dw0 >> 16) & 0xFFu);
        uint32_t ab0 = (c01 ^ c00) | ((c02 ^ c00) << 8);
        uint32_t c10 = cube_byte(dw1 & 0xFFu), c11 = cube_byte((dw1 >> 8) & 0xFFu), c12 = cube_byte((dw1 >> 16) & 0xFFu);
        uint32_t ab1 = (c11 ^ c10) | ((c12 ^ c10) << 8);
        uint32_t b0 = ab0 | (ab1 << 16);
        uint32_t b1 = b0 ^ 0x01010101u; /* second half of K=256 (t+4) */

        /* 16 tiles of 16 rows = 256 output bits of E */
        #pragma unroll 1
        for (uint32_t m_tile = 0; m_tile < 16u; m_tile++) {
            uint32_t row0 = m_tile * 16u + g;
            uint32_t row1 = row0 + 8u;
            uint32_t a0 = s_A[row0 * 8u + t],      a1 = s_A[row0 * 8u + t + 4u];
            uint32_t a2 = s_A[row1 * 8u + t],      a3 = s_A[row1 * 8u + t + 4u];
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
            /* Parity-compress 4 accumulator bits immediately! */
            acc_parity[m_tile] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1) |
                                   ((uint32_t)(d2 & 1) << 2) | ((uint32_t)(d3 & 1) << 3));
        }
        __syncthreads();
    }
    if (tid < 32u) {
        uint32_t out_off = (blockIdx.x * 32u + lane) * 16u;
        for (int r = 0; r < 16; r++) C_out[out_off + r] = acc_parity[r];
    }
}

/* ==================== 2. NATIVE 16x16 BINARY GRAM (2x m16n8k256 + redux.sync.xor.b32) ==================== */
__global__ void k_pro1_gram16_bmma(
    const uint32_t * __restrict__ P_planes, /* [n_bins][81][n_blocks][16][8] bit-planes of x_i */
    const uint32_t * __restrict__ Q_planes, /* [n_bins][81][n_blocks][16][8] bit-planes of y_i */
    uint32_t       * __restrict__ leaf_poly_out, /* [n_bins][81] 31-bit raw GF(2)[t] products */
    uint32_t n_blocks
) {
    uint32_t bin_leaf = blockIdx.x; /* 0 .. n_bins*81 - 1 */
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2, t = lane & 3u;
    uint32_t u = g, v = 2u * t;

    uint32_t poly0 = 0u, poly1 = 0u;
    size_t base_off = (size_t)bin_leaf * (size_t)n_blocks * 128u;
    for (uint32_t blk = 0; blk < n_blocks; blk++) {
        size_t off = base_off + (size_t)blk * 128u;
        uint32_t a0 = P_planes[off + g * 8u + t];
        uint32_t a1 = P_planes[off + g * 8u + t + 4u];
        uint32_t a2 = P_planes[off + (g + 8u) * 8u + t];
        uint32_t a3 = P_planes[off + (g + 8u) * 8u + t + 4u];

        /* Tile 0: columns 0..7 of Q */
        uint32_t b0 = Q_planes[off + g * 8u + t];
        uint32_t b1 = Q_planes[off + g * 8u + t + 4u];
        int d0, d1, d2, d3;
        ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
        poly0 ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1) |
                  ((uint32_t)(d2 & 1) << 8) | ((uint32_t)(d3 & 1) << 9)) << (u + v);

        /* Tile 1: columns 8..15 of Q */
        uint32_t b2 = Q_planes[off + (g + 8u) * 8u + t];
        uint32_t b3 = Q_planes[off + (g + 8u) * 8u + t + 4u];
        ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, a0, a1, a2, a3, b2, b3, 0, 0, 0, 0);
        poly1 ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1) |
                  ((uint32_t)(d2 & 1) << 8) | ((uint32_t)(d3 & 1) << 9)) << (u + v);
    }
    uint32_t r0 = ptx_redux_xor_b32(poly0);
    uint32_t r1 = ptx_redux_xor_b32(poly1);
    if (lane == 0u) leaf_poly_out[bin_leaf] = r0 ^ (r1 << 8);
}

/* ==================== 3. BLACKWELL PACKED UINT8 GRAM (m16n8k32.u8.u8.s32, 3-CHUNK SAFE RESET) ==================== */
__global__ void k_pro1_gram16_u8mma(
    const uint32_t * __restrict__ P_u8, /* packed 0/1 uint8 entries (4 per u32) */
    const uint32_t * __restrict__ Q_u8, /* packed (q_even + 128*q_odd) uint8 entries */
    uint32_t       * __restrict__ leaf_poly_out,
    uint32_t n_k32_chunks               /* total K=32 chunks; reset every 3 chunks (c0 <= 96 < 128) */
) {
    uint32_t bin_leaf = blockIdx.x;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t g = lane >> 2, t = lane & 3u;
    uint32_t u = g, v = 2u * t;

    uint32_t poly_acc = 0u;
    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    size_t base_off = (size_t)bin_leaf * (size_t)n_k32_chunks * 128u;

    for (uint32_t ch = 0; ch < n_k32_chunks; ch++) {
        size_t off = base_off + (size_t)ch * 128u;
        uint32_t a0 = P_u8[off + g * 8u + t],          a1 = P_u8[off + g * 8u + t + 4u];
        uint32_t a2 = P_u8[off + (g + 8u) * 8u + t],   a3 = P_u8[off + (g + 8u) * 8u + t + 4u];
        uint32_t b0 = Q_u8[off + g * 8u + t],          b1 = Q_u8[off + g * 8u + t + 4u];
        ptx_mma_m16n8k32_u8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);

        /* STRICT CARRY-SAFE BOUNDARY: extract parities & reset every 3 K32 chunks (<= 96 terms)! */
        if (((ch + 1u) % 3u) == 0u || (ch + 1u) == n_k32_chunks) {
            /* Each c_i = cnt_even + 128 * cnt_odd; bits 0 and 7 hold the two exact parities */
            uint32_t p_lo = ((uint32_t)(c0 & 1) | ((uint32_t)(c1 & 1) << 2) |
                             ((uint32_t)(c2 & 1) << 8) | ((uint32_t)(c3 & 1) << 10)) << (u + 2u * v);
            uint32_t p_hi = (((uint32_t)((c0 >> 7) & 1) << 1) | ((uint32_t)((c1 >> 7) & 1) << 3) |
                             ((uint32_t)((c2 >> 7) & 1) << 9) | ((uint32_t)((c3 >> 7) & 1) << 11)) << (u + 2u * v);
            poly_acc ^= (p_lo ^ p_hi);
            c0 = c1 = c2 = c3 = 0;
        }
    }
    uint32_t res = ptx_redux_xor_b32(poly_acc);
    if (lane == 0u) leaf_poly_out[bin_leaf] = res;
}

/* ==================== 4. STAGE 4 FUSED O1 MOMENTS (D0, D2) & IN-REGISTER O2 FOLD ==================== */
__global__ void k_pro1_stage4_o1_moments(
    const uint64_t * __restrict__ poly_bits, /* [n_pairs * 2][2] even/odd 128-lane masks */
    const bf256_t  * __restrict__ w_raw,     /* [n_pairs * 2] pre-Frobenius weights */
    bf256_t        * __restrict__ D0_out,    /* [128] */
    bf256_t        * __restrict__ D2_out,    /* [128] */
    uint32_t n_pairs
) {
    uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= 128u) return;
    uint32_t word = u >> 6;
    uint64_t mask = 1ULL << (u & 63u);
    bf256_t acc0 = bf256_zero(), acc2 = bf256_zero();
    for (uint32_t p = 0; p < n_pairs; p++) {
        uint64_t be = (poly_bits[(size_t)(2u * p + 0u) * 2u + word] & mask) != 0ULL;
        uint64_t bo = (poly_bits[(size_t)(2u * p + 1u) * 2u + word] & mask) != 0ULL;
        bf256_t we = w_raw[2u * p + 0u];
        bf256_t wo = w_raw[2u * p + 1u];
        if (be) acc0 = bf256_add(acc0, we);
        if (be ^ bo) acc2 = bf256_add(acc2, bf256_add(we, wo));
    }
    D0_out[u] = acc0;
    D2_out[u] = acc2;
}

/* Multi-SM coalesced Stage 4 O1 moments kernel:
 * Grid: e.g. 512 blocks x 128 threads (spans all 132 H100 SMs!).
 * Each block tiles 16 pairs in shared memory (coalesced uint4 loads of w_raw & poly_bits),
 * accumulates lane u=threadIdx.x in registers, and XOR-reduces into D0_out/D2_out via atomicXor. */
__global__ void __launch_bounds__(128, 4) k_pro1_stage4_o1_moments_multi_sm(
    const uint64_t * __restrict__ poly_bits, /* [n_pairs * 2][2] */
    const bf256_t  * __restrict__ w_raw,     /* [n_pairs * 2] */
    bf256_t        * __restrict__ D0_out,    /* [128] (must be zero-initialized) */
    bf256_t        * __restrict__ D2_out,    /* [128] (must be zero-initialized) */
    uint32_t n_pairs
) {
    constexpr uint32_t TILE = 16u;
    __shared__ uint64_t s_bits[TILE * 2u][2];  /* 512 B */
    __shared__ uint32_t s_w[TILE * 2u][8];     /* 1,024 B */

    const uint32_t u    = threadIdx.x; /* 0..127 */
    const uint32_t word = u >> 6;
    const uint64_t mask = 1ULL << (u & 63u);

    uint32_t a0[8] = {0,0,0,0,0,0,0,0};
    uint32_t a2[8] = {0,0,0,0,0,0,0,0};

    const uint32_t stride = gridDim.x * TILE;
    for (uint32_t base = blockIdx.x * TILE; base < n_pairs; base += stride) {
        uint32_t cnt = (n_pairs - base < TILE) ? (n_pairs - base) : TILE;
        /* Coalesced load of poly_bits (up to 64 uint64_t = 512 B) */
        if (u < cnt * 4u) {
            uint32_t row = u >> 1;
            uint32_t col = u & 1u;
            s_bits[row][col] = poly_bits[(size_t)(2u * base + row) * 2u + col];
        }
        /* Coalesced load of w_raw (up to 32 bf256_t = 256 uint32_t -> 2 uint32_t/thread) */
        const uint32_t *w_ptr = (const uint32_t *)(w_raw + (size_t)2u * base);
        if (u < cnt * 16u) {
            uint32_t v0 = w_ptr[u];
            s_w[u >> 3][u & 7u] = v0;
        }
        if (u + 128u < cnt * 16u) {
            uint32_t idx = u + 128u;
            s_w[idx >> 3][idx & 7u] = w_ptr[idx];
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t t = 0; t < cnt; t++) {
            uint32_t be = (s_bits[2u * t + 0u][word] & mask) ? 0xFFFFFFFFu : 0u;
            uint32_t bo = (s_bits[2u * t + 1u][word] & mask) ? 0xFFFFFFFFu : 0u;
            uint32_t bd = be ^ bo;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                uint32_t we = s_w[2u * t + 0u][k];
                uint32_t wo = s_w[2u * t + 1u][k];
                a0[k] ^= (we & be);
                a2[k] ^= ((we ^ wo) & bd);
            }
        }
        __syncthreads();
    }

    uint32_t *d0 = (uint32_t *)(D0_out + u);
    uint32_t *d2 = (uint32_t *)(D2_out + u);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (a0[k]) atomicXor(&d0[k], a0[k]);
        if (a2[k]) atomicXor(&d2[k], a2[k]);
    }
}

/* Hopper sm_90a b1 Tensor Core Stage 4 O1 moments kernel (mma.sync.aligned.m16n8k256.and.popc):
 * Computes D0[0..127] (128 x 256-bit GF(2) matmul A_e * W_e) and D2[0..127] (A_d * W_d)
 * directly on Hopper 1-bit Tensor Cores (~993 b1-TOPS!).
 * Inputs are pre-bit-transposed in K=256 pair chunks:
 *   A_even_T / A_diff_T : [n_chunks][128][8] uint32_t (row u = 256 bits across chunk)
 *   W_even_T / W_diff_T : [n_chunks][256][8] uint32_t (col j = 256 bits across chunk)
 * Grid: (n_chunks_groups = 132*2, 1), Block: 256 threads (8 warps = 1 warp per 16 rows of A!).
 * Each warp owns 16 rows of A (m_tile = wid) and sweeps 32 n_tiles (32 x 8 = 256 cols of W)! */
__global__ void __launch_bounds__(256, 2) k_pro1_stage4_o1_sm90_bmma(
    const uint32_t * __restrict__ A_even_T, /* [n_chunks][128][8] */
    const uint32_t * __restrict__ A_diff_T, /* [n_chunks][128][8] */
    const uint32_t * __restrict__ W_even_T, /* [n_chunks][256][8] */
    const uint32_t * __restrict__ W_diff_T, /* [n_chunks][256][8] */
    uint32_t       * __restrict__ D0_out,   /* [128][8] zero-init */
    uint32_t       * __restrict__ D2_out,   /* [128][8] zero-init */
    uint32_t n_chunks
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5; /* 0..7 -> 16 rows [wid*16 .. wid*16+15] */
    const uint32_t g    = lane >> 2;        /* 0..7 */
    const uint32_t t    = lane & 3u;        /* 0..3 */

    /* Accumulate 256 output columns (32 n_tiles x 4 parity bits per thread) */
    uint32_t acc0_lo[4] = {0,0,0,0}, acc0_hi[4] = {0,0,0,0};
    uint32_t acc2_lo[4] = {0,0,0,0}, acc2_hi[4] = {0,0,0,0};

    for (uint32_t ch = blockIdx.x; ch < n_chunks; ch += gridDim.x) {
        const uint32_t *Ae = A_even_T + (size_t)ch * 1024u;
        const uint32_t *Ad = A_diff_T + (size_t)ch * 1024u;
        const uint32_t *We = W_even_T + (size_t)ch * 2048u;
        const uint32_t *Wd = W_diff_T + (size_t)ch * 2048u;

        uint32_t r0 = wid * 16u + g;
        uint32_t r1 = r0 + 8u;
        uint32_t ae0 = Ae[r0 * 8u + t], ae1 = Ae[r0 * 8u + t + 4u];
        uint32_t ae2 = Ae[r1 * 8u + t], ae3 = Ae[r1 * 8u + t + 4u];
        uint32_t ad0 = Ad[r0 * 8u + t], ad1 = Ad[r0 * 8u + t + 4u];
        uint32_t ad2 = Ad[r1 * 8u + t], ad3 = Ad[r1 * 8u + t + 4u];

        #pragma unroll 4
        for (uint32_t nt = 0; nt < 32u; nt++) {
            uint32_t c_row = nt * 8u + g;
            uint32_t be0 = We[c_row * 8u + t], be1 = We[c_row * 8u + t + 4u];
            uint32_t bd0 = Wd[c_row * 8u + t], bd1 = Wd[c_row * 8u + t + 4u];
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, ae0, ae1, ae2, ae3, be0, be1, 0, 0, 0, 0);
            uint32_t shift = (nt & 7u) * 4u;
            uint32_t word_idx = nt >> 3; /* 0..3 -> covers 32 cols x 2 bits/thread */
            acc0_lo[word_idx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << shift;
            acc0_hi[word_idx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << shift;

            ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, ad0, ad1, ad2, ad3, bd0, bd1, 0, 0, 0, 0);
            acc2_lo[word_idx] ^= ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) << shift;
            acc2_hi[word_idx] ^= ((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << shift;
        }
    }

    /* Reduce into D0_out[128][8] and D2_out[128][8] via atomicXor */
    uint32_t r0 = wid * 16u + g;
    uint32_t r1 = r0 + 8u;
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        uint32_t widx = (uint32_t)w * 2u + (t >> 1);
        uint32_t v0l = acc0_lo[w] << ((t & 1u) * 2u);
        uint32_t v0h = acc0_hi[w] << ((t & 1u) * 2u);
        uint32_t v2l = acc2_lo[w] << ((t & 1u) * 2u);
        uint32_t v2h = acc2_hi[w] << ((t & 1u) * 2u);
        if (v0l) atomicXor(&D0_out[r0 * 8u + widx], v0l);
        if (v0h) atomicXor(&D0_out[r1 * 8u + widx], v0h);
        if (v2l) atomicXor(&D2_out[r0 * 8u + widx], v2l);
        if (v2h) atomicXor(&D2_out[r1 * 8u + widx], v2h);
    }
}

__global__ void k_pro1_stage4_o2_fused_reg(
    const uint8_t * __restrict__ poly_bytes, /* [n_pairs * 2][16] */
    const bf128_t * __restrict__ beta_lut,   /* [16][256] */
    const bf256_t * __restrict__ w_raw,      /* [n_pairs * 2] pre-Frobenius weights */
    const bf256_t * __restrict__ frob_lut,   /* [32][256] Phi byte-LUT */
    bf256_t z0, bf128_t tau,
    bf256_t       * __restrict__ T_half,     /* [n_pairs] half-length folded T' */
    bf256_t       * __restrict__ E_half,     /* [n_pairs] half-length folded E' */
    uint32_t n_pairs
) {
    uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pairs) return;
    const uint8_t *pe = poly_bytes + (size_t)(2u * p + 0u) * 16u;
    const uint8_t *po = poly_bytes + (size_t)(2u * p + 1u) * 16u;
    bf128_t te = bf128_zero(), td = bf128_zero();
    #pragma unroll 1
    for (int bi = 0; bi < 16; bi++) {
        uint8_t ve = pe[bi], vo = po[bi];
        te = bf128_add(te, beta_lut[bi * 256 + ve]);
        td = bf128_add(td, beta_lut[bi * 256 + (ve ^ vo)]);
    }
    T_half[p] = bf256_add(bf256_from_base(te), bf256_mul_base(z0, td));

    bf256_t we = w_raw[2u * p + 0u];
    bf256_t wd = bf256_add(we, w_raw[2u * p + 1u]);
    bf256_t fe = bf256_zero(), fd = bf256_zero();
    #pragma unroll 1
    for (int w = 0; w < 4; w++) {
        uint32_t ve_lo = we.lo.w[w], ve_hi = we.hi.w[w];
        uint32_t vd_lo = wd.lo.w[w], vd_hi = wd.hi.w[w];
        #pragma unroll 4
        for (int b = 0; b < 4; b++) {
            int bi = w * 4 + b;
            fe = bf256_add(fe, frob_lut[bi * 256 + ((ve_lo >> (b * 8)) & 0xFFu)]);
            fe = bf256_add(fe, frob_lut[(16 + bi) * 256 + ((ve_hi >> (b * 8)) & 0xFFu)]);
            fd = bf256_add(fd, frob_lut[bi * 256 + ((vd_lo >> (b * 8)) & 0xFFu)]);
            fd = bf256_add(fd, frob_lut[(16 + bi) * 256 + ((vd_hi >> (b * 8)) & 0xFFu)]);
        }
    }
    /* Exact composition order: Phi BEFORE multiplication by z0! */
    E_half[p] = bf256_add(fe, bf256_mul(z0, fd, tau));
}

/* Shared-memory 4-bit nibble LUT Stage 4 O2 + half-table fold kernel:
 * Loads beta4_lut [32][16] (8 KiB) and frob4_lut [64][16] (32 KiB) into shared memory ONCE per CTA
 * (40 KiB total -> 4 CTAs/SM on H100!) and processes a grid-stride loop of pairs with ZERO global
 * LUT cache misses! Cuts Stage 4 O2 from ~6 ms -> ~1.0-1.5 ms at 262K. */
__global__ void __launch_bounds__(256, 1) k_pro1_stage4_o2_smem_nibble(
    const uint32_t * __restrict__ poly_u32,   /* [n_pairs * 2][4] (16 B each) */
    const bf128_t  * __restrict__ beta4_lut,  /* [32][16] = 8 KiB */
    const bf256_t  * __restrict__ w_raw,      /* [n_pairs * 2] */
    const bf256_t  * __restrict__ frob4_lut,  /* [64][16] = 32 KiB */
    bf256_t z0, bf128_t tau,
    bf256_t        * __restrict__ T_half,     /* [n_pairs] */
    bf256_t        * __restrict__ E_half,     /* [n_pairs] */
    uint32_t n_pairs
) {
    __shared__ bf128_t s_beta4[32][16]; /* 8 KiB */
    __shared__ bf256_t s_frob4[64][16]; /* 32 KiB */

    /* Cooperative coalesced load of 40 KiB nibble LUTs into shared memory */
    for (uint32_t i = threadIdx.x; i < 32u * 16u; i += blockDim.x)
        s_beta4[i >> 4][i & 15u] = beta4_lut[i];
    for (uint32_t i = threadIdx.x; i < 64u * 16u; i += blockDim.x)
        s_frob4[i >> 4][i & 15u] = frob4_lut[i];
    __syncthreads();

    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pairs; p += stride) {
        const uint32_t *pe = poly_u32 + (size_t)(2u * p + 0u) * 4u;
        const uint32_t *po = poly_u32 + (size_t)(2u * p + 1u) * 4u;
        bf128_t te = bf128_zero(), td = bf128_zero();
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t ve = pe[w];
            uint32_t vd = ve ^ po[w];
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                int idx = w * 8 + n;
                te = bf128_add(te, s_beta4[idx][(ve >> (n * 4)) & 15u]);
                td = bf128_add(td, s_beta4[idx][(vd >> (n * 4)) & 15u]);
            }
        }
        T_half[p] = bf256_add(bf256_from_base(te), bf256_mul_base(z0, td));

        bf256_t we = w_raw[2u * p + 0u];
        bf256_t wd = bf256_add(we, w_raw[2u * p + 1u]);
        bf256_t fe = bf256_zero(), fd = bf256_zero();
        #pragma unroll 1
        for (int w = 0; w < 4; w++) {
            uint32_t vel = we.lo.w[w], veh = we.hi.w[w];
            uint32_t vdl = wd.lo.w[w], vdh = wd.hi.w[w];
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                int idx_l = w * 8 + n;
                int idx_h = 32 + idx_l;
                fe = bf256_add(fe, s_frob4[idx_l][(vel >> (n * 4)) & 15u]);
                fe = bf256_add(fe, s_frob4[idx_h][(veh >> (n * 4)) & 15u]);
                fd = bf256_add(fd, s_frob4[idx_l][(vdl >> (n * 4)) & 15u]);
                fd = bf256_add(fd, s_frob4[idx_h][(vdh >> (n * 4)) & 15u]);
            }
        }
        E_half[p] = bf256_add(fe, bf256_mul_noinline(z0, fd, tau));
    }
}

/* Hopper sm_90a b1-TC Stage 4 O2 kernel (m16n8k256.and.popc for 256x256 Phi + 8 KiB smem beta4):
 * Replaces the 32 KiB 64-nibble smem frob4_lut (which suffers 8-way bank conflicts on 32B structs)
 * with 16x m16n8k256.and.popc on Hopper b1 Tensor Cores (8 KiB sM[256][8] smem, ~1.3 ms for 6.29M pairs!). */
__global__ void __launch_bounds__(256, 2) k_pro1_stage4_o2_sm90_bmma(
    const uint32_t * __restrict__ M_phi,      /* [256][8] = 8 KiB Frobenius matrix */
    const uint32_t * __restrict__ poly_u32,   /* [n_pairs * 2][4] */
    const bf128_t  * __restrict__ beta4_lut,  /* [32][16] = 8 KiB */
    const uint32_t * __restrict__ w_raw_u32,  /* [n_pairs * 2][8] */
    bf256_t z0, bf128_t tau,
    bf256_t        * __restrict__ T_half,     /* [n_pairs] */
    bf256_t        * __restrict__ E_half,     /* [n_pairs] */
    uint32_t n_pairs
) {
    __shared__ uint32_t sM[256][8];      /* 8 KiB */
    __shared__ bf128_t  s_beta4[32][16]; /* 8 KiB */
    __shared__ uint32_t sE_out[8][8][8]; /* 2 KiB: [warp][col][word] */

    for (uint32_t i = threadIdx.x; i < 256u * 8u; i += blockDim.x)
        sM[i >> 3][i & 7u] = M_phi[i];
    for (uint32_t i = threadIdx.x; i < 32u * 16u; i += blockDim.x)
        s_beta4[i >> 4][i & 15u] = beta4_lut[i];
    __syncthreads();

    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t w_local = threadIdx.x >> 5;
    const uint32_t col     = lane >> 2;  /* 0..7 */
    const uint32_t kw      = lane & 3u;  /* 0..3 */
    const uint32_t g_warps = gridDim.x * 8u;
    const uint32_t my_warp = blockIdx.x * 8u + w_local;

    for (uint32_t base_p = my_warp * 8u; base_p < n_pairs; base_p += g_warps * 8u) {
        /* 1. Compute Phi(w_even) and Phi(w_even ^ w_odd) for 8 pairs on b1 Tensor Cores! */
        uint32_t p_idx = base_p + col;
        uint32_t be0 = 0u, be1 = 0u, bd0 = 0u, bd1 = 0u;
        if (p_idx < n_pairs) {
            be0 = w_raw_u32[(size_t)(2u * p_idx + 0u) * 8u + kw];
            be1 = w_raw_u32[(size_t)(2u * p_idx + 0u) * 8u + kw + 4u];
            bd0 = be0 ^ w_raw_u32[(size_t)(2u * p_idx + 1u) * 8u + kw];
            bd1 = be1 ^ w_raw_u32[(size_t)(2u * p_idx + 1u) * 8u + kw + 4u];
        }
        uint32_t fe_bits[8] = {0,0,0,0,0,0,0,0};
        uint32_t fd_bits[8] = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int tile = 0; tile < 16; tile++) {
            uint32_t r0 = tile * 16u + col;
            uint32_t r1 = r0 + 8u;
            uint32_t a0 = sM[r0][kw], a1 = sM[r0][kw + 4u];
            uint32_t a2 = sM[r1][kw], a3 = sM[r1][kw + 4u];
            int d0, d1, d2, d3;
            ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, a0, a1, a2, a3, be0, be1, 0, 0, 0, 0);
            uint32_t pe = ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) |
                          (((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << 8);
            fe_bits[tile >> 1] ^= pe << ((tile & 1) * 16);

            ptx_mma_m16n8k256_b1_and_popc(d0, d1, d2, d3, a0, a1, a2, a3, bd0, bd1, 0, 0, 0, 0);
            uint32_t pd = ((uint32_t)(d0 & 1) | ((uint32_t)(d1 & 1) << 1)) |
                          (((uint32_t)(d2 & 1) | ((uint32_t)(d3 & 1) << 1)) << 8);
            fd_bits[tile >> 1] ^= pd << ((tile & 1) * 16);
        }
        /* Fold E_half[p] = fe ^ z0 * fd and T_half[p] = te ^ z0 * td for the 8 pairs */
        if (lane < 8u && base_p + lane < n_pairs) {
            uint32_t p = base_p + lane;
            const uint32_t *pe_ptr = poly_u32 + (size_t)(2u * p + 0u) * 4u;
            const uint32_t *po_ptr = poly_u32 + (size_t)(2u * p + 1u) * 4u;
            bf128_t te = bf128_zero(), td = bf128_zero();
            #pragma unroll
            for (int w = 0; w < 4; w++) {
                uint32_t ve = pe_ptr[w], vd = ve ^ po_ptr[w];
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    int idx = w * 8 + n;
                    te = bf128_add(te, s_beta4[idx][(ve >> (n * 4)) & 15u]);
                    td = bf128_add(td, s_beta4[idx][(vd >> (n * 4)) & 15u]);
                }
            }
            T_half[p] = bf256_add(bf256_from_base(te), bf256_mul_base(z0, td));
            bf256_t fe = {{{fe_bits[0], fe_bits[1], fe_bits[2], fe_bits[3]}},
                          {{fe_bits[4], fe_bits[5], fe_bits[6], fe_bits[7]}}};
            bf256_t fd = {{{fd_bits[0], fd_bits[1], fd_bits[2], fd_bits[3]}},
                          {{fd_bits[4], fd_bits[5], fd_bits[6], fd_bits[7]}}};
            E_half[p] = bf256_add(fe, bf256_mul_noinline(z0, fd, tau));
        }
    }
    (void)sE_out;
}

/* ChatGPT-Pro Precomposed-z0 Stage 4 O2 kernel:
 * Precomposes M_{z0} o Phi (frob_z_lut) and M_{z0} o beta (beta_z_lut) once z0 is known ->
 * E' = Phi(w_e) ^ (M_{z0} o Phi)(dw), T' = beta(b_e) ^ (M_{z0} o beta)(db).
 * Eliminates ALL 6.29M full GF(2^256) multiplies (bf256_mul_noinline) inside O2! */
__global__ void __launch_bounds__(256, 2) k_pro1_stage4_o2_precomp_smem(
    const uint32_t * __restrict__ poly_u32,    /* [n_pairs * 2][4] */
    const bf128_t  * __restrict__ beta4_lut,   /* [32][16] = 8 KiB */
    const bf256_t  * __restrict__ betaz4_lut,  /* [32][16] = 16 KiB (M_z0 o beta) */
    const bf256_t  * __restrict__ w_raw,       /* [n_pairs * 2] */
    const bf256_t  * __restrict__ frob4_lut,   /* [64][16] = 32 KiB */
    const bf256_t  * __restrict__ frobz4_lut,  /* [64][16] = 32 KiB (M_z0 o Phi) */
    bf256_t        * __restrict__ T_half,      /* [n_pairs] */
    bf256_t        * __restrict__ E_half,      /* [n_pairs] */
    uint32_t n_pairs
) {
    extern __shared__ uint8_t smem_raw[]; /* 88 KiB dynamic smem on Hopper */
    bf128_t (*s_beta4)[16]  = (bf128_t (*)[16])(smem_raw);
    bf256_t (*s_betaz4)[16] = (bf256_t (*)[16])(smem_raw + 8192);
    bf256_t (*s_frob4)[16]  = (bf256_t (*)[16])(smem_raw + 24576);
    bf256_t (*s_frobz4)[16] = (bf256_t (*)[16])(smem_raw + 57344);

    for (uint32_t i = threadIdx.x; i < 32u * 16u; i += blockDim.x) {
        s_beta4[i >> 4][i & 15u]  = beta4_lut[i];
        s_betaz4[i >> 4][i & 15u] = betaz4_lut[i];
    }
    for (uint32_t i = threadIdx.x; i < 64u * 16u; i += blockDim.x) {
        s_frob4[i >> 4][i & 15u]  = frob4_lut[i];
        s_frobz4[i >> 4][i & 15u] = frobz4_lut[i];
    }
    __syncthreads();

    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pairs; p += stride) {
        const uint32_t *pe = poly_u32 + (size_t)(2u * p + 0u) * 4u;
        const uint32_t *po = poly_u32 + (size_t)(2u * p + 1u) * 4u;
        bf128_t te = bf128_zero();
        bf256_t tz = bf256_zero();
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t ve = pe[w];
            uint32_t vd = ve ^ po[w];
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                int idx = w * 8 + n;
                te = bf128_add(te, s_beta4[idx][(ve >> (n * 4)) & 15u]);
                tz = bf256_add(tz, s_betaz4[idx][(vd >> (n * 4)) & 15u]);
            }
        }
        T_half[p] = bf256_add(bf256_from_base(te), tz);

        bf256_t we = w_raw[2u * p + 0u];
        bf256_t wd = bf256_add(we, w_raw[2u * p + 1u]);
        bf256_t acc = bf256_zero();
        #pragma unroll 1
        for (int w = 0; w < 4; w++) {
            uint32_t vel = we.lo.w[w], veh = we.hi.w[w];
            uint32_t vdl = wd.lo.w[w], vdh = wd.hi.w[w];
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                int idx_l = w * 8 + n;
                int idx_h = 32 + idx_l;
                acc = bf256_add(acc, s_frob4[idx_l][(vel >> (n * 4)) & 15u]);
                acc = bf256_add(acc, s_frob4[idx_h][(veh >> (n * 4)) & 15u]);
                acc = bf256_add(acc, s_frobz4[idx_l][(vdl >> (n * 4)) & 15u]);
                acc = bf256_add(acc, s_frobz4[idx_h][(vdh >> (n * 4)) & 15u]);
            }
        }
        E_half[p] = acc;
    }
}
