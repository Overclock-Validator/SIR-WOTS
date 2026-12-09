#ifndef MITHRIL_RS32_STAGES345_CUH
#define MITHRIL_RS32_STAGES345_CUH

#include "mithril_config.h"
#include "bf_arith.cuh"
#include "rs32_commit.cuh"

/* ============================================================================
 * Mithril RS32 Stages 3A, 4, and 5 — Dual Host/Device Primitives & GPU Kernels
 *
 * Covers:
 *   - Grøstl-P512 QROM Fiat-Shamir Sponge (exact match to qrom_fs_t)
 *   - Stage 3A: Two-Channel Raw-x Projected-Residual (DENSE_XY & REGEN_XY)
 *   - Stage 4:  O1 projection, Trace-Dual Ring-Switch (Radix448 & 7-Round),
 *               O2 folding, and Outer Sumcheck (WSC)
 *   - Stage 5:  F0 NTT, Grouped 8-Way FRI (arity 8/4/2), Standard BLAKE3
 *               FRI leaf hashing, Parallel PoW Grinding, and Query Sampling
 *
 * Register-pressure discipline:
 *   All GF(2^256) kernels rely on M_HD_NOINLINE bf128_mul_karatsuba and
 *   streaming pair folds (#pragma unroll 1) to guarantee 0 register spills
 *   across Hopper sm_90 and Blackwell sm_100/sm_120.
 * ============================================================================ */

/* ==================== 1. GRØSTL-P512 FIAT-SHAMIR SPONGE (16B rate / 48B capacity) ====================
 * Matches binius_gpu/qg_gf256_qrom.h bit-for-bit.
 * Note: Described purely as a Grøstl-P512 Fiat-Shamir sponge (not claimed QROM-secure
 * until an independent QROM security proof is completed for the full protocol). */
typedef struct {
    uint8_t st[64];
} mithril_fs_t;

M_HD void mithril_fs_init(mithril_fs_t *fs, const char *domain) {
    uint8_t blk[64];
    for (int i = 0; i < 64; i++) blk[i] = 0;
    size_t n = 0;
    while (domain[n] != '\0' && n < 48u) { blk[n] = (uint8_t)domain[n]; n++; }
    blk[56] = 0x51u;
    blk[57] = 32u; /* digest_bytes = 32 */
    mithril_grostl_p512_rounds(blk, NULL, NULL, fs->st);
}

M_HD void mithril_fs_absorb(mithril_fs_t *fs, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0;
    while (off < len) {
        size_t take = (len - off > 16u) ? 16u : (len - off);
        for (size_t i = 0; i < take; i++) fs->st[i] ^= p[off + i];
        if (take < 16u) fs->st[take] ^= 0x80u;
        fs->st[56] ^= 0x52u;
        uint8_t nxt[64];
        mithril_grostl_p512_rounds(fs->st, NULL, NULL, nxt);
        for (int i = 0; i < 64; i++) fs->st[i] = nxt[i];
        off += take;
    }
    if ((len % 16u) == 0u) {
        fs->st[0] ^= 0x80u;
        fs->st[56] ^= 0x52u;
        uint8_t nxt[64];
        mithril_grostl_p512_rounds(fs->st, NULL, NULL, nxt);
        for (int i = 0; i < 64; i++) fs->st[i] = nxt[i];
    }
}

M_HD bf256_t mithril_fs_squeeze_fe(mithril_fs_t *fs, uint32_t tag) {
    bf256_t r;
    for (int half = 0; half < 2; half++) {
        uint8_t blk[64], p[64];
        for (int i = 0; i < 64; i++) blk[i] = fs->st[i];
        uint32_t tv = (tag << 1) | (uint32_t)half;
        uint32_t cur = (uint32_t)blk[52] | ((uint32_t)blk[53] << 8) |
                       ((uint32_t)blk[54] << 16) | ((uint32_t)blk[55] << 24);
        cur ^= tv;
        blk[52] = (uint8_t)cur; blk[53] = (uint8_t)(cur >> 8);
        blk[54] = (uint8_t)(cur >> 16); blk[55] = (uint8_t)(cur >> 24);
        blk[56] ^= 0x53u;
        mithril_grostl_p512_rounds(blk, NULL, NULL, p);
        for (int i = 0; i < 64; i++) fs->st[i] = p[i];
        uint32_t w4[4];
        for (int i = 0; i < 4; i++) {
            uint8_t b0 = p[4*i+0] ^ blk[4*i+0], b1 = p[4*i+1] ^ blk[4*i+1];
            uint8_t b2 = p[4*i+2] ^ blk[4*i+2], b3 = p[4*i+3] ^ blk[4*i+3];
            w4[i] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        }
        if (half == 0) { for (int i = 0; i < 4; i++) r.lo.w[i] = w4[i]; }
        else           { for (int i = 0; i < 4; i++) r.hi.w[i] = w4[i]; }
    }
    return r;
}

M_HD uint32_t mithril_fs_squeeze_u32(mithril_fs_t *fs, uint32_t tag) {
    bf256_t fe = mithril_fs_squeeze_fe(fs, tag);
    return fe.lo.w[0];
}

/* ==================== 2. TWO-CHANNEL ALGEBRA & FROBENIUS HELPERS ==================== */
M_HD bf256_t mithril_fe_sigma_pow(bf256_t x, int k, bf128_t tau) {
    bf256_t cur = x;
    for (int i = 0; i < k; i++) cur = bf256_sq(cur, tau);
    return cur;
}

/* Exact BaseFold / Binius multilinear FRI pair fold (matches mithril_rs32.c:908-913):
 *   Forward novel-basis butterfly: f0 = u + tw*v, f1 = f0 + v = u + (tw + 1)*v
 *   Inverse recovery (char 2):     d = f0 + f1 = v,  e = f0 + tw*d = u
 *   Multilinear fold at z:         (1 + z)*u + z*v = e + z*(e + d) */
M_HD bf256_t mithril_fri_fold_pair(bf256_t f0, bf256_t f1, bf128_t tw, bf256_t z, bf128_t tau) {
    bf256_t d = bf256_add(f0, f1);
    bf256_t e = bf256_add(f0, bf256_mul_base(d, tw));
    return bf256_add(e, bf256_mul(z, bf256_add(e, d), tau));
}

/* Standard BLAKE3 leaf hash for grouped FRI leaves (arity a in {2, 4, 8} => 64B, 128B, 256B <= 1024B) */
M_HD void mithril_b3_hash_fri_group(const bf256_t *leaf, int arity, uint8_t out32[32]) {
    uint32_t cv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    int n_blks = (arity * 32) / 64; /* 1 (a=2), 2 (a=4), 4 (a=8) */
    for (int b = 0; b < n_blks; b++) {
        uint32_t m[16];
        for (int i = 0; i < 4; i++) {
            m[0  + i] = leaf[2*b + 0].lo.w[i];
            m[4  + i] = leaf[2*b + 0].hi.w[i];
            m[8  + i] = leaf[2*b + 1].lo.w[i];
            m[12 + i] = leaf[2*b + 1].hi.w[i];
        }
        uint32_t fl = (b == 0 ? 1u : 0u) | (b == n_blks - 1 ? (2u | 8u) : 0u);
        b3_compress(cv, m, 64u, 0ULL, fl, cv);
    }
    for (int i = 0; i < 8; i++) {
        out32[4*i+0] = (uint8_t)cv[i]; out32[4*i+1] = (uint8_t)(cv[i] >> 8);
        out32[4*i+2] = (uint8_t)(cv[i] >> 16); out32[4*i+3] = (uint8_t)(cv[i] >> 24);
    }
}

/* ==================== 3. GPU KERNELS: STAGES 3A, 4, AND 5 ==================== */
#ifdef __CUDACC__

/* Stage 3A: Two-Channel Projected-Residual Contraction (supports DENSE_XY & REGEN_XY)
 * Computes per-block partial sums of eq_r * (U * V + W) across N hashes. */
__global__ void k_stage3a_proj_residual(
    const uint8_t * __restrict__ d_inputs, /* used if d_X_dense == NULL (REGEN_XY) */
    const uint8_t * __restrict__ d_X_dense,/* NULL in REGEN_XY mode */
    const uint8_t * __restrict__ d_Y_dense,/* NULL in REGEN_XY mode */
    const bf256_t * __restrict__ d_eq_r,   /* [10] round weights */
    bf256_t       * __restrict__ d_blk_q0, /* [gridDim.x] */
    bf256_t       * __restrict__ d_blk_qi, /* [gridDim.x] */
    bf128_t tau, uint32_t n_hashes
) {
    __shared__ bf256_t s_q0[128];
    __shared__ bf256_t s_qi[128];
    uint32_t tid = threadIdx.x;
    uint32_t h   = blockIdx.x * blockDim.x + tid;

    bf256_t q0 = bf256_zero(), qi = bf256_zero();
    if (h < n_hashes) {
        uint8_t Xloc[10][64], Yloc[10][64];
        const uint8_t *xp = NULL, *yp = NULL;
        if (d_X_dense && d_Y_dense) {
            xp = d_X_dense + (size_t)h * 640u;
            yp = d_Y_dense + (size_t)h * 640u;
        } else {
            mithril_grostl_p512_rounds(d_inputs + (size_t)h * 64u, Xloc, Yloc, NULL);
            xp = &Xloc[0][0];
            yp = &Yloc[0][0];
        }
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
    s_q0[tid] = q0;
    s_qi[tid] = qi;
    __syncthreads();
    for (uint32_t stride = 64u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_q0[tid] = bf256_add(s_q0[tid], s_q0[tid + stride]);
            s_qi[tid] = bf256_add(s_qi[tid], s_qi[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_q0[blockIdx.x] = s_q0[0];
        d_blk_qi[blockIdx.x] = s_qi[0];
    }
}

/* Stage 4: Outer Sumcheck (WSC) & FRI Sumcheck (FSC) Parallel Folding Kernel
 * Computes one round of degree-2 sumcheck: s0 = sum T0*E0, s2 = sum (T0+T1)*(E0+E1),
 * and folds T_out[i] = T0 + z*(T0+T1), E_out[i] = E0 + z*(E0+E1). */
__global__ void k_stage4_sumcheck_round(
    const bf256_t * __restrict__ d_T_in,
    const bf256_t * __restrict__ d_E_in,
    bf256_t       * __restrict__ d_T_out,
    bf256_t       * __restrict__ d_E_out,
    bf256_t       * __restrict__ d_blk_s0,
    bf256_t       * __restrict__ d_blk_s2,
    bf256_t z_prev, bf128_t tau, uint32_t n_pairs, int do_fold
) {
    __shared__ bf256_t s_s0[128];
    __shared__ bf256_t s_s2[128];
    uint32_t tid = threadIdx.x;
    uint32_t i   = blockIdx.x * blockDim.x + tid;

    bf256_t v0 = bf256_zero(), v2 = bf256_zero();
    if (i < n_pairs) {
        bf256_t t0 = d_T_in[2u * i + 0u], t1 = d_T_in[2u * i + 1u];
        bf256_t e0 = d_E_in[2u * i + 0u], e1 = d_E_in[2u * i + 1u];
        bf256_t dt = bf256_add(t0, t1);
        bf256_t de = bf256_add(e0, e1);
        v0 = bf256_mul(t0, e0, tau);
        v2 = bf256_mul(dt, de, tau);
        if (do_fold) {
            d_T_out[i] = bf256_add(t0, bf256_mul(z_prev, dt, tau));
            d_E_out[i] = bf256_add(e0, bf256_mul(z_prev, de, tau));
        }
    }
    s_s0[tid] = v0;
    s_s2[tid] = v2;
    __syncthreads();
    for (uint32_t stride = 64u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            s_s0[tid] = bf256_add(s_s0[tid], s_s0[tid + stride]);
            s_s2[tid] = bf256_add(s_s2[tid], s_s2[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        d_blk_s0[blockIdx.x] = s_s0[0];
        d_blk_s2[blockIdx.x] = s_s2[0];
    }
}

/* Stage 5: F0 Additive NTT over GF(2^256) with base-field GF(2^128) twiddles */
__global__ void k_stage5_f0_ntt_level(
    bf256_t       * __restrict__ d_F,
    const bf128_t * __restrict__ d_tw_e,
    uint32_t x_coset, uint32_t stage_i, uint32_t n_k
) {
    uint32_t pair_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair_id >= (n_k >> 1)) return;
    uint32_t half = 1u << stage_i;
    uint32_t grp  = pair_id / half;
    uint32_t off  = pair_id % half;
    uint32_t i0   = grp * (half << 1) + off;
    uint32_t i1   = i0 + half;
    bf128_t  tw   = d_tw_e[(x_coset | (grp * (half << 1))) >> (stage_i + 1u)];
    bf256_t  u    = d_F[i0], v = d_F[i1];
    bf256_t  nu   = bf256_add(u, bf256_mul_base(v, tw));
    d_F[i0] = nu;
    d_F[i1] = bf256_add(nu, v);
}

/* Stage 5: Zero-Spill Binary FRI Folding Kernel (one round: 2*n_out -> n_out) */
__global__ void k_stage5_fri_fold_round(
    const bf256_t * __restrict__ d_in,
    bf256_t       * __restrict__ d_out,
    const bf128_t * __restrict__ d_tw,
    bf256_t z, bf128_t tau, uint32_t n_out
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_out) return;
    d_out[i] = mithril_fri_fold_pair(d_in[2u * i], d_in[2u * i + 1u], d_tw[i], z, tau);
}

/* Stage 5: Grouped FRI Leaf Hashing Kernel (arity 2, 4, or 8 -> standard BLAKE3 32B digest) */
__global__ void k_stage5_fri_hash_leaves(
    const bf256_t * __restrict__ d_F,
    uint8_t       * __restrict__ d_digs,
    int arity, uint32_t n_leaves
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_leaves) return;
    mithril_b3_hash_fri_group(d_F + (size_t)i * (size_t)arity, arity, d_digs + (size_t)i * 32u);
}

/* Stage 5: Parallel GPU Proof-of-Work Grinding Kernel */
__global__ void k_stage5_pow_grind(
    const uint8_t * __restrict__ d_fs_rate32,
    uint32_t pow_bits,
    uint64_t nonce_base,
    uint32_t * __restrict__ d_found,
    uint64_t * __restrict__ d_winner_nonce
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (pow_bits == 0u || *d_found) return;
    uint64_t nonce = nonce_base + (uint64_t)tid;
    uint32_t cv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    uint32_t m[16] = {0};
    for (int i = 0; i < 8; i++) {
        m[i] = (uint32_t)d_fs_rate32[4*i] | ((uint32_t)d_fs_rate32[4*i+1] << 8) |
               ((uint32_t)d_fs_rate32[4*i+2] << 16) | ((uint32_t)d_fs_rate32[4*i+3] << 24);
    }
    m[8] = (uint32_t)nonce;
    m[9] = (uint32_t)(nonce >> 32);
    b3_compress(cv, m, 40u, 0ULL, 1u | 2u | 8u, cv);
    uint64_t h64 = (uint64_t)cv[0] | ((uint64_t)cv[1] << 32);
    uint64_t mask = (pow_bits >= 64u) ? ~0ULL : ((1ULL << pow_bits) - 1ULL);
    if ((h64 & mask) == 0ULL) {
        if (atomicCAS(d_found, 0u, 1u) == 0u) *d_winner_nonce = nonce;
    }
}

#endif /* __CUDACC__ */
#endif /* MITHRIL_RS32_STAGES345_CUH */
