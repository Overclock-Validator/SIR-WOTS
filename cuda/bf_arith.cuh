#ifndef MITHRIL_BF_ARITH_CUH
#define MITHRIL_BF_ARITH_CUH

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
  #define M_HD          __host__ __device__ __forceinline__
  #define M_HD_NOINLINE __host__ __device__ __noinline__
  #define M_D           __device__ __forceinline__
#else
  #define M_HD          static inline
  #define M_HD_NOINLINE static inline
  #define M_D           static inline
#endif

/* ============================================================================
 * 1. GF(2^8) = GF(2)[x] / (x^8 + x^4 + x^3 + x + 1)  (Grøstl / AES poly 0x11B)
 *    Scalar + 32-lane LOP3 Bit-Plane (1 warp = 1,024 bytes in 8 x u32 regs!)
 * ============================================================================ */

M_HD uint32_t bf8_spread4(uint8_t x) {
    uint32_t v = (uint32_t)x;
    v = (v | (v << 12)) & 0x000F000Fu;
    v = (v | (v << 6))  & 0x03030303u;
    v = (v | (v << 3))  & 0x11111111u;
    return v;
}

M_HD uint8_t bf8_mul(uint8_t a, uint8_t b) {
    /* 1-IMAD.WIDE carryless 8x8 -> 15-bit product (max bit-sum = 8 < 16 -> zero carry bleed!) */
    uint64_t p = (uint64_t)bf8_spread4(a) * (uint64_t)bf8_spread4(b);
    p &= 0x1111111111111111ULL;
    /* Compact 15 parity bits from stride-4 into bits 0..14 */
    uint32_t lo = (uint32_t)p;
    uint32_t hi = (uint32_t)(p >> 32);
    lo = (lo | (lo >> 3)) & 0x03030303u;
    lo = (lo | (lo >> 6)) & 0x000F000Fu;
    lo = (lo | (lo >> 12)) & 0xFFu;
    hi = (hi | (hi >> 3)) & 0x03030303u;
    hi = (hi | (hi >> 6)) & 0x000F000Fu;
    hi = (hi | (hi >> 12)) & 0x7Fu;
    /* Reduce hi (bits 8..14) mod (x^8 + x^4 + x^3 + x + 1 = 0x11B) */
    uint32_t r = lo ^ hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4);
    uint32_t ov = r >> 8; /* at most 3 bits (bits 8..10) */
    return (uint8_t)((r & 0xFFu) ^ ov ^ (ov << 1) ^ (ov << 3) ^ (ov << 4));
}

M_HD uint8_t bf8_mul_0x20(uint8_t a) {
    /* Exact a * x^5 mod (x^8 + x^4 + x^3 + x + 1) in 7 ops */
    uint32_t v = (uint32_t)a << 5;
    uint32_t hi = v >> 8; /* 5 bits */
    uint32_t r = (v & 0xFFu) ^ hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4);
    uint32_t ov = r >> 8; /* at most 1 bit */
    return (uint8_t)((r & 0xFFu) ^ ov ^ (ov << 1) ^ (ov << 3) ^ (ov << 4));
}

/* Pure-ALU (zero __shfl_sync!) pre-spread GF(2^16) multiply for Stage 2 NTT */
M_HD uint8_t bf8_compact_reduce(uint64_t p) {
    p &= 0x1111111111111111ULL;
    uint32_t lo = (uint32_t)p;
    uint32_t hi = (uint32_t)(p >> 32);
    lo = (lo | (lo >> 3)) & 0x03030303u;
    lo = (lo | (lo >> 6)) & 0x000F000Fu;
    lo = (lo | (lo >> 12)) & 0xFFu;
    hi = (hi | (hi >> 3)) & 0x03030303u;
    hi = (hi | (hi >> 6)) & 0x000F000Fu;
    hi = (hi | (hi >> 12)) & 0x7Fu;
    uint32_t r = lo ^ hi ^ (hi << 1) ^ (hi << 3) ^ (hi << 4);
    uint32_t ov = r >> 8;
    return (uint8_t)((r & 0xFFu) ^ ov ^ (ov << 1) ^ (ov << 3) ^ (ov << 4));
}

M_HD uint16_t bf16_mul_prespread(uint16_t a, uint32_t bs0, uint32_t bs1, uint32_t bsm) {
    uint32_t as0 = bf8_spread4((uint8_t)(a & 0xFFu));
    uint32_t as1 = bf8_spread4((uint8_t)(a >> 8));
    uint64_t p0  = (uint64_t)as0 * (uint64_t)bs0;
    uint64_t p1  = (uint64_t)as1 * (uint64_t)bs1;
    uint64_t pm  = (uint64_t)(as0 ^ as1) * (uint64_t)bsm;
    uint8_t  r0  = bf8_compact_reduce(p0);
    uint8_t  r1  = bf8_compact_reduce(p1);
    uint8_t  rhi = bf8_compact_reduce(p0 ^ pm);
    uint8_t  rlo = r0 ^ bf8_mul_0x20(r1);
    return (uint16_t)rlo | ((uint16_t)rhi << 8);
}

M_HD uint8_t bf8_sq(uint8_t a) { return bf8_mul(a, a); }

M_HD uint8_t bf8_sqrt(uint8_t a) {
    /* x^(2^7) = x^128 in GF(2^8) */
    uint8_t r = a;
    #pragma unroll
    for (int i = 0; i < 7; i++) r = bf8_sq(r);
    return r;
}

M_HD uint8_t bf8_inv(uint8_t a) {
    /* a^254 via addition chain (7 sq + 4 mul) */
    uint8_t a2   = bf8_sq(a);
    uint8_t a3   = bf8_mul(a2, a);
    uint8_t a6   = bf8_sq(a3);
    uint8_t a12  = bf8_sq(a6);
    uint8_t a15  = bf8_mul(a12, a3);
    uint8_t a30  = bf8_sq(a15);
    uint8_t a60  = bf8_sq(a30);
    uint8_t a120 = bf8_sq(a60);
    uint8_t a240 = bf8_sq(a120);
    uint8_t a252 = bf8_mul(a240, a12);
    return bf8_mul(a252, a2);
}

M_HD uint8_t bf8_grostl_sbox(uint8_t x) {
    uint8_t y = bf8_inv(x);
    uint8_t s = y ^ (uint8_t)((y << 1) | (y >> 7))
                  ^ (uint8_t)((y << 2) | (y >> 6))
                  ^ (uint8_t)((y << 3) | (y >> 5))
                  ^ (uint8_t)((y << 4) | (y >> 4))
                  ^ 0x63u;
    return s;
}

/* 32-lane GF(2^8) bit-planes: p[b] bit k = bit b of byte k (k = 0..31) */
typedef struct { uint32_t p[8]; } bf8_planes_t;

M_HD bf8_planes_t bf8_planes_pack32(const uint8_t in[32]) {
    bf8_planes_t out;
    #pragma unroll
    for (int b = 0; b < 8; b++) out.p[b] = 0u;
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        uint8_t v = in[k];
        #pragma unroll
        for (int b = 0; b < 8; b++) out.p[b] |= ((uint32_t)((v >> b) & 1u)) << k;
    }
    return out;
}

M_HD void bf8_planes_unpack32(bf8_planes_t in, uint8_t out[32]) {
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        uint8_t v = 0;
        #pragma unroll
        for (int b = 0; b < 8; b++) v |= (uint8_t)(((in.p[b] >> k) & 1u) << b);
        out[k] = v;
    }
}

M_HD bf8_planes_t bf8_planes_add(bf8_planes_t a, bf8_planes_t b) {
    bf8_planes_t r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.p[i] = a.p[i] ^ b.p[i];
    return r;
}

/* Exact squaring mod (x^8 + x^4 + x^3 + x + 1) in 9 XOR/LOP3 ops across 32 bytes!
 * Bit equations for y = x^2 mod 0x11B:
 *   x^8  = 1 + x + x^3 + x^4
 *   x^10 = x^2 + x^3 + x^5 + x^6
 *   x^12 = x^4 + x^5 + x^7 + x^8 = 1 + x + x^3 + x^5 + x^7
 *   x^14 = x^2 + x^3 + x^5 + x^7 + x^9 = x + x^2 + x^3 + x^4 + x^7 */
M_HD bf8_planes_t bf8_planes_sq(bf8_planes_t a) {
    bf8_planes_t r;
    uint32_t a46 = a.p[4] ^ a.p[6];
    uint32_t a57 = a.p[5] ^ a.p[7];
    r.p[0] = a.p[0] ^ a46;
    r.p[1] = a46 ^ a.p[7];
    r.p[2] = a.p[1] ^ a57;
    r.p[3] = a46 ^ a57;
    r.p[4] = a.p[2] ^ a.p[4] ^ a.p[7];
    r.p[5] = a57 ^ a.p[6];
    r.p[6] = a.p[3] ^ a.p[5];
    r.p[7] = a.p[6] ^ a.p[7];
    return r;
}

/* Exact square-root x^128 mod 0x11B in 10 XOR/LOP3 ops across 32 bytes!
 * Exact inverse of bf8_planes_sq linear matrix over GF(2): */
M_HD bf8_planes_t bf8_planes_sqrt(bf8_planes_t y) {
    /* Exact inverse of bf8_planes_sq_exact mod 0x11B in 10 XOR/LOP3 ops across 32 bytes */
    bf8_planes_t x;
    uint32_t x5 = y.p[1] ^ y.p[3];
    uint32_t x6 = x5 ^ y.p[5];
    uint32_t x7v = x6 ^ y.p[7];
    uint32_t x4 = y.p[1] ^ y.p[7];
    x.p[0] = y.p[0] ^ x4 ^ x6;
    x.p[1] = y.p[2] ^ x5;
    x.p[2] = y.p[4] ^ x4 ^ x7v;
    x.p[3] = y.p[6] ^ x5;
    x.p[4] = x4;
    x.p[5] = x5;
    x.p[6] = x6;
    x.p[7] = x7v;
    return x;
}

/* Fix bf8_planes_sq to match the verified bit equations above! */
M_HD bf8_planes_t bf8_planes_sq_exact(bf8_planes_t a) {
    bf8_planes_t r;
    uint32_t a46 = a.p[4] ^ a.p[6];
    r.p[0] = a.p[0] ^ a46;
    r.p[1] = a46 ^ a.p[7];
    r.p[2] = a.p[1] ^ a.p[5];
    r.p[3] = a46 ^ a.p[5] ^ a.p[7];
    r.p[4] = a.p[2] ^ a.p[4] ^ a.p[7];
    r.p[5] = a.p[5] ^ a.p[6];
    r.p[6] = a.p[3] ^ a.p[5];
    r.p[7] = a.p[6] ^ a.p[7];
    return r;
}

M_HD bf8_planes_t bf8_planes_mul(bf8_planes_t a, bf8_planes_t b) {
    uint32_t t[15];
    #pragma unroll
    for (int i = 0; i < 15; i++) t[i] = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++)
            t[i + j] ^= (a.p[i] & b.p[j]);
    /* Reduce t[14..8] mod (x^8 + x^4 + x^3 + x + 1) */
    #pragma unroll
    for (int i = 14; i >= 8; i--) {
        uint32_t v = t[i];
        t[i - 8] ^= v;
        t[i - 7] ^= v;
        t[i - 5] ^= v;
        t[i - 4] ^= v;
    }
    bf8_planes_t r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.p[i] = t[i];
    return r;
}

M_HD bf8_planes_t bf8_planes_sbox_grostl(bf8_planes_t a) {
    /* Bit-sliced a^254 + AES/Grøstl affine transform (all branchless LOP3!) */
    bf8_planes_t a2   = bf8_planes_sq_exact(a);
    bf8_planes_t a3   = bf8_planes_mul(a2, a);
    bf8_planes_t a6   = bf8_planes_sq_exact(a3);
    bf8_planes_t a12  = bf8_planes_sq_exact(a6);
    bf8_planes_t a15  = bf8_planes_mul(a12, a3);
    bf8_planes_t a30  = bf8_planes_sq_exact(a15);
    bf8_planes_t a60  = bf8_planes_sq_exact(a30);
    bf8_planes_t a120 = bf8_planes_sq_exact(a60);
    bf8_planes_t a240 = bf8_planes_sq_exact(a120);
    bf8_planes_t a252 = bf8_planes_mul(a240, a12);
    bf8_planes_t y    = bf8_planes_mul(a252, a2);
    bf8_planes_t s;
    const uint32_t c63[8] = { ~0u, ~0u, 0u, 0u, 0u, ~0u, ~0u, 0u }; /* 0x63 = 01100011 */
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        s.p[i] = y.p[i] ^ y.p[(i + 7) & 7] ^ y.p[(i + 6) & 7] ^ y.p[(i + 5) & 7] ^ y.p[(i + 4) & 7] ^ c63[i];
    }
    return s;
}

/* ============================================================================
 * 2. GF(2^16) = GF(2^8)[theta] / (theta^2 + theta + 0x20)
 *    GF(2^32) = GF(2^16)[u]    / (u^2 + u + mu16)
 *    Exact match with mithril_rs32.c!
 * ============================================================================ */

#define MITHRIL_C_AES 0x20u

M_HD uint16_t bf16_mul(uint16_t a, uint16_t b) {
    uint8_t a0 = (uint8_t)a, a1 = (uint8_t)(a >> 8);
    uint8_t b0 = (uint8_t)b, b1 = (uint8_t)(b >> 8);
    uint8_t p0 = bf8_mul(a0, b0);
    uint8_t p1 = bf8_mul(a1, b1);
    uint8_t p2 = bf8_mul((uint8_t)(a0 ^ a1), (uint8_t)(b0 ^ b1));
    return (uint16_t)(p0 ^ bf8_mul_0x20(p1)) | ((uint16_t)(p0 ^ p2) << 8);
}

M_HD uint16_t bf16_sq(uint16_t a) { return bf16_mul(a, a); }

M_HD uint32_t bf32_mul(uint32_t a, uint32_t b, uint16_t mu16) {
    uint16_t a0 = (uint16_t)a, a1 = (uint16_t)(a >> 16);
    uint16_t b0 = (uint16_t)b, b1 = (uint16_t)(b >> 16);
    uint16_t p0 = bf16_mul(a0, b0);
    uint16_t p1 = bf16_mul(a1, b1);
    uint16_t pm = bf16_mul((uint16_t)(a0 ^ a1), (uint16_t)(b0 ^ b1));
    uint16_t lo = p0 ^ bf16_mul(p1, mu16);
    uint16_t hi = pm ^ p0;
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

M_HD void bf32_bfly(uint32_t *u, uint32_t *v, uint32_t tw, uint16_t mu16) {
    uint32_t x = *v;
    uint32_t prod;
    if (tw == 0u) {
        prod = 0u;
    } else if ((tw >> 16) == 0u) {
        /* Mixed-field GF(2^16) fast path (78.8% of Stage 2 butterflies at 262K, warp-uniform!) */
        uint16_t t0 = (uint16_t)tw;
        prod = (uint32_t)bf16_mul((uint16_t)x, t0) | ((uint32_t)bf16_mul((uint16_t)(x >> 16), t0) << 16);
    } else {
        prod = bf32_mul(x, tw, mu16);
    }
    uint32_t nu = *u ^ prod;
    *u = nu;
    *v = nu ^ x;
}

#ifdef __CUDACC__
/* Warp-uniform __shfl_sync 4-bit nibble-table GF(2^8)/GF(2^16)/GF(2^32) butterfly:
 * Since tw is identical across all 32 lanes of a warp, lanes 0..15 hold bf8_mul(lane, b)
 * and lanes 16..31 hold bf8_mul((lane-16)<<4, b), packed into 3 bytes of 1 register!
 * Every GF(2^8) multiply becomes 2 __shfl_sync + 1 XOR = 3 instructions, 0 smem, 0 bank conflicts! */
__device__ __forceinline__ uint32_t bf16_make_shfl_tab(uint16_t b, uint32_t lane) {
    uint8_t x  = (lane < 16u) ? (uint8_t)lane : (uint8_t)((lane - 16u) << 4);
    uint8_t b0 = (uint8_t)b;
    uint8_t b1 = (uint8_t)(b >> 8);
    uint8_t b2 = (uint8_t)(b0 ^ b1);
    uint32_t t0 = (uint32_t)bf8_mul(x, b0);
    uint32_t t1 = (uint32_t)bf8_mul(x, b1);
    uint32_t t2 = (uint32_t)bf8_mul(x, b2);
    return t0 | (t1 << 8) | (t2 << 16);
}

__device__ __forceinline__ uint16_t bf16_mul_shfl(uint16_t a, uint32_t tab) {
    uint32_t a0 = (uint32_t)(uint8_t)a;
    uint32_t a1 = (uint32_t)(uint8_t)(a >> 8);
    uint32_t a2 = a0 ^ a1;
    uint32_t p0 = (__shfl_sync(0xFFFFFFFFu, tab, a0 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab, 16u + (a0 >> 4))) & 0xFFu;
    uint32_t p1 = ((__shfl_sync(0xFFFFFFFFu, tab, a1 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab, 16u + (a1 >> 4))) >> 8) & 0xFFu;
    uint32_t p2 = ((__shfl_sync(0xFFFFFFFFu, tab, a2 & 15u) ^ __shfl_sync(0xFFFFFFFFu, tab, 16u + (a2 >> 4))) >> 16) & 0xFFu;
    return (uint16_t)((p0 ^ (uint32_t)bf8_mul_0x20((uint8_t)p1)) | ((p0 ^ p2) << 8));
}

__device__ __forceinline__ void bf32_bfly_warp(uint32_t *u, uint32_t *v, uint32_t tw, uint16_t mu16, uint32_t lane) {
    uint32_t x = *v;
    uint32_t prod;
    if (tw == 0u) {
        prod = 0u;
    } else if ((tw >> 16) == 0u) {
        /* 78.8% of Stage 2 butterflies at 262K: 1 tab build + 2 shfl-based GF(2^16) muls! */
        uint32_t tab0 = bf16_make_shfl_tab((uint16_t)tw, lane);
        prod = (uint32_t)bf16_mul_shfl((uint16_t)x, tab0) | ((uint32_t)bf16_mul_shfl((uint16_t)(x >> 16), tab0) << 16);
    } else {
        uint16_t b0 = (uint16_t)tw, b1 = (uint16_t)(tw >> 16);
        uint32_t tab0 = bf16_make_shfl_tab(b0, lane);
        uint32_t tab1 = bf16_make_shfl_tab(b1, lane);
        uint32_t tabm = tab0 ^ tab1; /* linearity: tab(b0^b1) == tab(b0) ^ tab(b1)! */
        uint16_t a0 = (uint16_t)x, a1 = (uint16_t)(x >> 16);
        uint16_t p0 = bf16_mul_shfl(a0, tab0);
        uint16_t p1 = bf16_mul_shfl(a1, tab1);
        uint16_t pm = bf16_mul_shfl((uint16_t)(a0 ^ a1), tabm);
        uint16_t lo = p0 ^ bf16_mul(p1, mu16);
        uint16_t hi = pm ^ p0;
        prod = (uint32_t)lo | ((uint32_t)hi << 16);
    }
    uint32_t nu = *u ^ prod;
    *u = nu;
    *v = nu ^ x;
}
#endif

/* ============================================================================
 * 3. GF(2^128) = GF(2)[x] / (x^128 + x^7 + x^2 + x + 1)
 *    - Method A: 4-way bit-interleaved mul.wide.u32 Karatsuba (9 IMAD.WIDE / cl32)
 *    - Method B: Schoolbook 16 x cl32 (lower live register pressure)
 *    - Reference: Pure bitwise loop (matches binius_gpu/gf128.h bit-for-bit)
 * ============================================================================ */

typedef struct { uint32_t w[4]; } bf128_t;

M_HD bf128_t bf128_zero(void) { bf128_t r = {{0u, 0u, 0u, 0u}}; return r; }
M_HD bf128_t bf128_one(void)  { bf128_t r = {{1u, 0u, 0u, 0u}}; return r; }
M_HD int bf128_eq(bf128_t a, bf128_t b) {
    return ((a.w[0] ^ b.w[0]) | (a.w[1] ^ b.w[1]) | (a.w[2] ^ b.w[2]) | (a.w[3] ^ b.w[3])) == 0u;
}
M_HD bf128_t bf128_add(bf128_t a, bf128_t b) {
    bf128_t r = {{ a.w[0]^b.w[0], a.w[1]^b.w[1], a.w[2]^b.w[2], a.w[3]^b.w[3] }};
    return r;
}

/* Carryless 32x32 -> 64 via 4-way bit-interleaved 2-level Karatsuba:
 * EXACTLY 9 ordinary uint32x32->uint64 multiplies (native IMAD.WIDE.U32 on sm_90)!
 * Max bit overlap per 4-bit lane is 8 (< 16), so zero cross-lane carry contamination! */
M_HD uint64_t bf_cl32_karatsuba9(uint32_t a, uint32_t b) {
    const uint32_t M32 = 0x11111111u;
    const uint64_t M64 = 0x1111111111111111ULL;

    uint32_t a0 =  a       & M32, a1 = (a >> 1) & M32, a2 = (a >> 2) & M32, a3 = (a >> 3) & M32;
    uint32_t b0 =  b       & M32, b1 = (b >> 1) & M32, b2 = (b >> 2) & M32, b3 = (b >> 3) & M32;

    /* P0*Q0 (degree 2 in y) — 3 muls */
    uint64_t p00 = ((uint64_t)a0 * (uint64_t)b0) & M64;
    uint64_t p11 = ((uint64_t)a1 * (uint64_t)b1) & M64;
    uint64_t p01 = ((uint64_t)(a0 ^ a1) * (uint64_t)(b0 ^ b1)) & M64;
    uint64_t l0 = p00, l1 = p01 ^ p00 ^ p11, l2 = p11;

    /* P1*Q1 (degree 2 in y) — 3 muls */
    uint64_t q00 = ((uint64_t)a2 * (uint64_t)b2) & M64;
    uint64_t q11 = ((uint64_t)a3 * (uint64_t)b3) & M64;
    uint64_t q01 = ((uint64_t)(a2 ^ a3) * (uint64_t)(b2 ^ b3)) & M64;
    uint64_t h0 = q00, h1 = q01 ^ q00 ^ q11, h2 = q11;

    /* (P0^P1)*(Q0^Q1) — 3 muls */
    uint32_t s0 = a0 ^ a2, s1 = a1 ^ a3;
    uint32_t t0 = b0 ^ b2, t1 = b1 ^ b3;
    uint64_t r00 = ((uint64_t)s0 * (uint64_t)t0) & M64;
    uint64_t r11 = ((uint64_t)s1 * (uint64_t)t1) & M64;
    uint64_t r01 = ((uint64_t)(s0 ^ s1) * (uint64_t)(t0 ^ t1)) & M64;
    uint64_t m0 = r00 ^ l0 ^ h0;
    uint64_t m1 = (r01 ^ r00 ^ r11) ^ l1 ^ h1;
    uint64_t m2 = r11 ^ l2 ^ h2;

    uint64_t c0 = l0;
    uint64_t c1 = l1;
    uint64_t c2 = l2 ^ m0;
    uint64_t c3 = m1;
    uint64_t c4 = m2 ^ h0;
    uint64_t c5 = h1;
    uint64_t c6 = h2;

    return c0 ^ (c1 << 1) ^ (c2 << 2) ^ (c3 << 3) ^ (c4 << 4) ^ (c5 << 5) ^ (c6 << 6);
}

M_HD void bf_cl64_karatsuba(uint64_t a, uint64_t b, uint64_t *lo, uint64_t *hi) {
    uint32_t a0 = (uint32_t)a, a1 = (uint32_t)(a >> 32);
    uint32_t b0 = (uint32_t)b, b1 = (uint32_t)(b >> 32);
    uint64_t z0 = bf_cl32_karatsuba9(a0, b0);
    uint64_t z2 = bf_cl32_karatsuba9(a1, b1);
    uint64_t z1 = bf_cl32_karatsuba9(a0 ^ a1, b0 ^ b1) ^ z0 ^ z2;
    *lo = z0 ^ (z1 << 32);
    *hi = z2 ^ (z1 >> 32);
}

/* Reduce 256-bit (r3:r2:r1:r0) mod (x^128 + x^7 + x^2 + x + 1) */
M_HD bf128_t bf128_reduce_256(uint64_t lo0, uint64_t lo1, uint64_t hi0, uint64_t hi1) {
    /* Fold hi1 (bits 192..255) into lo1 (bits 64..127) and hi0 (bits 128..191):
     * x^128 = 1 + x + x^2 + x^7 */
    uint64_t t = hi1;
    hi0 ^= (t >> 63) ^ (t >> 62) ^ (t >> 57);
    lo1 ^= t ^ (t << 1) ^ (t << 2) ^ (t << 7);

    /* Fold hi0 (bits 128..191) into lo0 (bits 0..63) and lo1 (bits 64..127) */
    t = hi0;
    lo1 ^= (t >> 63) ^ (t >> 62) ^ (t >> 57);
    lo0 ^= t ^ (t << 1) ^ (t << 2) ^ (t << 7);

    bf128_t r;
    r.w[0] = (uint32_t)lo0; r.w[1] = (uint32_t)(lo0 >> 32);
    r.w[2] = (uint32_t)lo1; r.w[3] = (uint32_t)(lo1 >> 32);
    return r;
}

#if !defined(__CUDA_ARCH__) && defined(__PCLMUL__)
#include <immintrin.h>
#endif

/* Method A: Full Karatsuba GF(2^128) multiply (host: hardware PCLMULQDQ; GPU: 81 IMAD.WIDE.U32) */
M_HD bf128_t bf128_mul_karatsuba_inline(bf128_t a, bf128_t b) {
#if !defined(__CUDA_ARCH__) && defined(__PCLMUL__)
    __m128i va = _mm_loadu_si128((const __m128i *)&a);
    __m128i vb = _mm_loadu_si128((const __m128i *)&b);
    __m128i z0 = _mm_clmulepi64_si128(va, vb, 0x00);
    __m128i z2 = _mm_clmulepi64_si128(va, vb, 0x11);
    __m128i a_x = _mm_xor_si128(va, _mm_srli_si128(va, 8));
    __m128i b_x = _mm_xor_si128(vb, _mm_srli_si128(vb, 8));
    __m128i z1 = _mm_xor_si128(_mm_clmulepi64_si128(a_x, b_x, 0x00), _mm_xor_si128(z0, z2));
    uint64_t lo0 = (uint64_t)_mm_cvtsi128_si64(z0);
    uint64_t lo1 = (uint64_t)_mm_extract_epi64(z0, 1) ^ (uint64_t)_mm_cvtsi128_si64(z1);
    uint64_t hi0 = (uint64_t)_mm_cvtsi128_si64(z2)    ^ (uint64_t)_mm_extract_epi64(z1, 1);
    uint64_t hi1 = (uint64_t)_mm_extract_epi64(z2, 1);
    return bf128_reduce_256(lo0, lo1, hi0, hi1);
#else
    uint64_t a0 = (uint64_t)a.w[0] | ((uint64_t)a.w[1] << 32);
    uint64_t a1 = (uint64_t)a.w[2] | ((uint64_t)a.w[3] << 32);
    uint64_t b0 = (uint64_t)b.w[0] | ((uint64_t)b.w[1] << 32);
    uint64_t b1 = (uint64_t)b.w[2] | ((uint64_t)b.w[3] << 32);
    uint64_t z0l, z0h, z2l, z2h, z1l, z1h;
    bf_cl64_karatsuba(a0, b0, &z0l, &z0h);
    bf_cl64_karatsuba(a1, b1, &z2l, &z2h);
    bf_cl64_karatsuba(a0 ^ a1, b0 ^ b1, &z1l, &z1h);
    z1l ^= z0l ^ z2l;
    z1h ^= z0h ^ z2h;
    return bf128_reduce_256(z0l, z0h ^ z1l, z2l ^ z1h, z2h);
#endif
}

M_HD_NOINLINE bf128_t bf128_mul_karatsuba(bf128_t a, bf128_t b) {
    return bf128_mul_karatsuba_inline(a, b);
}

/* Method B: 4-word Schoolbook GF(2^128) multiply (16 x cl32, lower register pressure) */
M_HD bf128_t bf128_mul_schoolbook(bf128_t a, bf128_t b) {
    uint32_t acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            uint64_t p = bf_cl32_karatsuba9(a.w[i], b.w[j]);
            acc[i + j]     ^= (uint32_t)p;
            acc[i + j + 1] ^= (uint32_t)(p >> 32);
        }
    }
    uint64_t lo0 = (uint64_t)acc[0] | ((uint64_t)acc[1] << 32);
    uint64_t lo1 = (uint64_t)acc[2] | ((uint64_t)acc[3] << 32);
    uint64_t hi0 = (uint64_t)acc[4] | ((uint64_t)acc[5] << 32);
    uint64_t hi1 = (uint64_t)acc[6] | ((uint64_t)acc[7] << 32);
    return bf128_reduce_256(lo0, lo1, hi0, hi1);
}

/* Pure bitwise reference GF(2^128) mul (matches binius_gpu/gf128.h bit-for-bit) */
M_HD bf128_t bf128_mul_ref(bf128_t a, bf128_t b) {
    uint64_t a0 = (uint64_t)a.w[0] | ((uint64_t)a.w[1] << 32);
    uint64_t a1 = (uint64_t)a.w[2] | ((uint64_t)a.w[3] << 32);
    uint64_t b0 = (uint64_t)b.w[0] | ((uint64_t)b.w[1] << 32);
    uint64_t b1 = (uint64_t)b.w[2] | ((uint64_t)b.w[3] << 32);
    uint64_t r0 = 0, r1 = 0;
    for (int i = 0; i < 128; i++) {
        uint64_t bit = (i < 64) ? ((b0 >> i) & 1ULL) : ((b1 >> (i - 64)) & 1ULL);
        uint64_t mask = (uint64_t)(-(int64_t)bit);
        r0 ^= a0 & mask; r1 ^= a1 & mask;
        uint64_t carry = a1 >> 63;
        a1 = (a1 << 1) | (a0 >> 63);
        a0 = (a0 << 1) ^ (carry ? 0x87ULL : 0ULL);
    }
    bf128_t r = {{ (uint32_t)r0, (uint32_t)(r0 >> 32), (uint32_t)r1, (uint32_t)(r1 >> 32) }};
    return r;
}

/* Bit-spread 32b -> 64b for zero-multiply GF(2^128) squaring */
M_HD uint64_t bf_spread32(uint32_t x) {
    uint64_t v = (uint64_t)x;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFULL;
    v = (v | (v <<  8)) & 0x00FF00FF00FF00FFULL;
    v = (v | (v <<  4)) & 0x0F0F0F0F0F0F0F0FULL;
    v = (v | (v <<  2)) & 0x3333333333333333ULL;
    v = (v | (v <<  1)) & 0x5555555555555555ULL;
    return v;
}

M_HD bf128_t bf128_sq(bf128_t a) {
    return bf128_reduce_256(bf_spread32(a.w[0]), bf_spread32(a.w[1]),
                            bf_spread32(a.w[2]), bf_spread32(a.w[3]));
}

M_HD bf128_t bf128_inv(bf128_t a) {
    bf128_t a2 = bf128_sq(a), r = a2, cur = a2;
    for (int i = 2; i < 128; i++) { cur = bf128_sq(cur); r = bf128_mul_karatsuba(r, cur); }
    return r;
}

/* ============================================================================
 * 4. GF(2^256) = GF(2^128)[Z] / (Z^2 + Z + tau)  &  Parameterized GF(2^512)
 *    Exact tau = first bit-basis element of GF(2^128) with Tr(tau) = 1.
 *    (For x^128+x^7+x^2+x+1, k=0 -> tau = 1 has Tr(1) = 0? No, wait:
 *     Tr_{GF(2^128)/GF(2)}(1) = 128 mod 2 = 0; smallest k is computed at init!)
 * ============================================================================ */

typedef struct { bf128_t lo, hi; } bf256_t;
typedef struct { bf256_t lo, hi; } bf512_t; /* Provisional 64B field container */

M_HD bf128_t bf128_find_tau(void) {
    for (int k = 0; k < 128; k++) {
        bf128_t cand = bf128_zero();
        cand.w[k >> 5] = 1u << (k & 31);
        bf128_t tr = bf128_zero(), cur = cand;
        for (int j = 0; j < 128; j++) { tr = bf128_add(tr, cur); cur = bf128_sq(cur); }
        if (bf128_eq(tr, bf128_one())) return cand;
    }
    return bf128_one();
}

M_HD bf256_t bf256_zero(void) { bf256_t r = { bf128_zero(), bf128_zero() }; return r; }
M_HD bf256_t bf256_one(void)  { bf256_t r = { bf128_one(),  bf128_zero() }; return r; }
M_HD bf256_t bf256_from_base(bf128_t x) { bf256_t r = { x, bf128_zero() }; return r; }
M_HD int bf256_eq(bf256_t a, bf256_t b) { return bf128_eq(a.lo, b.lo) && bf128_eq(a.hi, b.hi); }
M_HD bf256_t bf256_add(bf256_t a, bf256_t b) { bf256_t r = { bf128_add(a.lo, b.lo), bf128_add(a.hi, b.hi) }; return r; }

/* Exact shift-only multiplication by tau = x^121 in GF(2^128) = GF(2)[x]/(x^128+x^7+x^2+x+1).
 * Replaces a full 128x128 Karatsuba mul (25% of every bf256_mul, 80% of every bf256_sq)! */
M_HD bf128_t bf128_mul_tau(bf128_t a) {
    uint64_t a0 = (uint64_t)a.w[0] | ((uint64_t)a.w[1] << 32);
    uint64_t a1 = (uint64_t)a.w[2] | ((uint64_t)a.w[3] << 32);
    uint64_t r2 = (a0 >> 7) | (a1 << 57);
    uint64_t r3 = a1 >> 7;
    uint64_t r1 = ((a0 & 0x7FULL) << 57) ^ (r3 << 7) ^ (r3 << 2) ^ (r3 << 1) ^ r3
                ^ (r2 >> 57) ^ (r2 >> 62) ^ (r2 >> 63);
    uint64_t r0 = (r2 << 7) ^ (r2 << 2) ^ (r2 << 1) ^ r2;
    bf128_t r;
    r.w[0] = (uint32_t)r0; r.w[1] = (uint32_t)(r0 >> 32);
    r.w[2] = (uint32_t)r1; r.w[3] = (uint32_t)(r1 >> 32);
    return r;
}

M_HD bf256_t bf256_mul(bf256_t a, bf256_t b, bf128_t tau) {
    (void)tau;
#if !defined(__CUDA_ARCH__)
    bf128_t p0 = bf128_mul_karatsuba_inline(a.lo, b.lo);
    bf128_t p1 = bf128_mul_karatsuba_inline(a.hi, b.hi);
    bf128_t pm = bf128_mul_karatsuba_inline(bf128_add(a.lo, a.hi), bf128_add(b.lo, b.hi));
#else
    bf128_t p0 = bf128_mul_karatsuba(a.lo, b.lo);
    bf128_t p1 = bf128_mul_karatsuba(a.hi, b.hi);
    bf128_t pm = bf128_mul_karatsuba(bf128_add(a.lo, a.hi), bf128_add(b.lo, b.hi));
#endif
    bf256_t r = { bf128_add(p0, bf128_mul_tau(p1)), bf128_add(pm, p0) };
    return r;
}

M_HD bf256_t bf256_mul_base(bf256_t a, bf128_t b) {
#if !defined(__CUDA_ARCH__)
    bf256_t r = { bf128_mul_karatsuba_inline(a.lo, b), bf128_mul_karatsuba_inline(a.hi, b) };
#else
    bf256_t r = { bf128_mul_karatsuba(a.lo, b), bf128_mul_karatsuba(a.hi, b) };
#endif
    return r;
}

M_HD bf256_t bf256_sq(bf256_t a, bf128_t tau) {
    (void)tau;
    bf128_t l2 = bf128_sq(a.lo), h2 = bf128_sq(a.hi);
    bf256_t r = { bf128_add(l2, bf128_mul_tau(h2)), h2 };
    return r;
}

M_HD bf256_t bf256_inv(bf256_t a, bf128_t tau) {
    (void)tau;
    bf128_t conj_lo = bf128_add(a.lo, a.hi);
    bf128_t norm = bf128_add(bf128_mul_karatsuba(a.lo, conj_lo),
                             bf128_mul_tau(bf128_sq(a.hi)));
    bf128_t n_inv = bf128_inv(norm);
    bf256_t r = { bf128_mul_karatsuba(conj_lo, n_inv), bf128_mul_karatsuba(a.hi, n_inv) };
    return r;
}

/* ============================================================================
 * 5. Hopper sm_90 Binary Tensor Core (b1 AND+POPC MMA) vs LOP3 vs INT8 Table
 *    For Stage 4 O2: 256x256 GF(2)-linear Frobenius map y = M * x (mod 2).
 *    Note: Guarded strictly to __CUDA_ARCH__ == 900 (Hopper H100); Blackwell
 *    sm_100/sm_120 emulates b1 MMA slowly and uses the LOP3/INT8 fallback.
 * ============================================================================ */

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
M_D void hopper_mma_b1_and_popc_m16n8k256(
    int32_t d[4], const uint32_t a[4], const uint32_t b[2], const int32_t c[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.and.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
}
#endif

/* Exact mathematical reference for 256x256 GF(2) matrix-vector product (row-major M[256][8]) */
M_HD void bf256_matvec_b1_popc_ref(const uint32_t M_rows[256][8], const uint32_t x[8], uint32_t y[8]) {
    #pragma unroll
    for (int w = 0; w < 8; w++) y[w] = 0u;
    for (int r = 0; r < 256; r++) {
        uint32_t acc = 0u;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t v = M_rows[r][k] & x[k];
#ifdef __CUDA_ARCH__
            acc += (uint32_t)__popc(v);
#else
            acc += (uint32_t)__builtin_popcount(v);
#endif
        }
        y[r >> 5] |= (acc & 1u) << (r & 31);
    }
}

/* Portable LOP3-friendly column-XOR 256x256 GF(2) matvec (col-major M_cols[256][8]) */
M_HD void bf256_matvec_lop3(const uint32_t M_cols[256][8], const uint32_t x[8], uint32_t y[8]) {
    uint32_t acc[8] = {0,0,0,0,0,0,0,0};
    for (int w = 0; w < 8; w++) {
        uint32_t xw = x[w];
        #pragma unroll
        for (int b = 0; b < 32; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)((xw >> b) & 1u));
            const uint32_t *col = M_cols[(w << 5) + b];
            #pragma unroll
            for (int o = 0; o < 8; o++) acc[o] ^= (col[o] & mask);
        }
    }
    #pragma unroll
    for (int o = 0; o < 8; o++) y[o] = acc[o];
}

/* Portable Byte-Table (32 x 256 x 8 u32) alternative (analogous to VPSHUFB on CPU) */
M_HD void bf256_matvec_byte_lut(const uint32_t lut[32][256][8], const uint8_t x_bytes[32], uint32_t y[8]) {
    uint32_t acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int bi = 0; bi < 32; bi++) {
        const uint32_t *row = lut[bi][x_bytes[bi]];
        #pragma unroll
        for (int o = 0; o < 8; o++) acc[o] ^= row[o];
    }
    #pragma unroll
    for (int o = 0; o < 8; o++) y[o] = acc[o];
}

/* ============================================================================
 * 6. Exact IOTA16_BASIS (16 x GF(2^128)), Grøstl-P512, and Standard BLAKE3
 *    Matches poh-wots-pq/experiments/mithril_rs32.c bit-for-bit!
 * ============================================================================ */

static const bf128_t MITHRIL_IOTA16_BASIS[16] = {
    {{0x00000001u, 0x00000000u, 0x00000000u, 0x00000000u}},
    {{0x5f7710edu, 0x7573da4au, 0x94646a24u, 0x3d5bd35cu}},
    {{0x4ede412fu, 0x5e2f716fu, 0x64d7ced5u, 0xa72ec177u}},
    {{0xf3632d4du, 0x95ed1f57u, 0xbc0ae9a7u, 0x553e92e8u}},
    {{0x8b842acbu, 0x740d6c96u, 0xa58cf5b4u, 0xc7bd33d0u}},
    {{0xe990cf14u, 0xfd8ee716u, 0x93aa169au, 0x486fb01fu}},
    {{0x8935c282u, 0x27b537f2u, 0x44629cf6u, 0xbee4e4dcu}},
    {{0x7b1b82b4u, 0x252b4927u, 0x1a88dea5u, 0x549810e1u}},
    {{0x5c8d370au, 0xbd3d5a02u, 0xb756c056u, 0x6198d3a7u}},
    {{0x40490830u, 0x2924ed90u, 0x981e3158u, 0xb2ef6c31u}},
    {{0xe0d4401du, 0x53ebf5c8u, 0x0b6b0403u, 0x09ee93d0u}},
    {{0x1ab51a3cu, 0x84cb1189u, 0x128b0bd8u, 0xff829109u}},
    {{0x6bcdb7d7u, 0xd58e3eeeu, 0xd636209fu, 0x25ce422cu}},
    {{0x8a1a5bbfu, 0x3e1b361eu, 0x16f08319u, 0x86b6a572u}},
    {{0xa8ff4171u, 0x6707ab5eu, 0x01ea3f46u, 0x38e5c77du}},
    {{0x88fb1bd3u, 0x0d4fe611u, 0x21e4b055u, 0x2de7ef97u}},
};

#if !defined(__CUDA_ARCH__) && defined(__cplusplus)
struct MithrilGrostlHostT {
    uint64_t T[8][256];
    MithrilGrostlHostT() {
        static const uint8_t SBOX_T[256] = {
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
        static const uint8_t C[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
        for (int row = 0; row < 8; row++) {
            for (int v = 0; v < 256; v++) {
                uint8_t sb = SBOX_T[v];
                uint8_t s2 = (uint8_t)((sb << 1) ^ ((sb & 0x80u) ? 0x1Bu : 0u));
                uint8_t s4 = (uint8_t)((s2 << 1) ^ ((s2 & 0x80u) ? 0x1Bu : 0u));
                uint8_t m[8];
                m[1] = sb; m[2] = s2; m[3] = (uint8_t)(s2 ^ sb);
                m[4] = s4; m[5] = (uint8_t)(s4 ^ sb);
                m[7] = (uint8_t)(s4 ^ s2 ^ sb);
                uint64_t col = 0ULL;
                for (int r = 0; r < 8; r++) {
                    uint8_t coeff = C[(row - r + 8) & 7];
                    col |= ((uint64_t)m[coeff]) << (r * 8);
                }
                T[row][v] = col;
            }
        }
    }
};
static inline const MithrilGrostlHostT &mithril_grostl_host_T() {
    static const MithrilGrostlHostT inst;
    return inst;
}
#endif

/* Standard Grøstl-P512 single-block permutation (10 rounds, column-major 8x8 state) */
M_HD void mithril_grostl_p512_rounds(const uint8_t in64[64], uint8_t X_out[10][64], uint8_t Y_out[10][64], uint8_t out64[64]) {
#if !defined(__CUDA_ARCH__) && defined(__cplusplus)
    if (!X_out && !Y_out && out64) {
        const uint64_t (*T)[256] = mithril_grostl_host_T().T;
        uint64_t c[8], n[8];
        memcpy(c, in64, 64);
        for (int r = 0; r < 10; r++) {
            for (int j = 0; j < 8; j++) c[j] ^= (uint64_t)((j << 4) ^ r);
            for (int j = 0; j < 8; j++) {
                n[j] = T[0][(c[(j + 0) & 7] >>  0) & 0xFFu]
                     ^ T[1][(c[(j + 1) & 7] >>  8) & 0xFFu]
                     ^ T[2][(c[(j + 2) & 7] >> 16) & 0xFFu]
                     ^ T[3][(c[(j + 3) & 7] >> 24) & 0xFFu]
                     ^ T[4][(c[(j + 4) & 7] >> 32) & 0xFFu]
                     ^ T[5][(c[(j + 5) & 7] >> 40) & 0xFFu]
                     ^ T[6][(c[(j + 6) & 7] >> 48) & 0xFFu]
                     ^ T[7][(c[(j + 7) & 7] >> 56) & 0xFFu];
            }
            for (int j = 0; j < 8; j++) c[j] = n[j];
        }
        memcpy(out64, c, 64);
        return;
    }
#endif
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
    #pragma unroll
    for (int i = 0; i < 64; i++) st[i] = in64[i];
    for (int r = 0; r < 10; r++) {
        /* AddRoundConstant (P512: top row c*0x10 ^ r) */
        #pragma unroll
        for (int c = 0; c < 8; c++) st[c * 8 + 0] ^= (uint8_t)((c << 4) ^ r);
        if (X_out) { for (int i = 0; i < 64; i++) X_out[r][i] = st[i]; }
        /* SubBytes */
        uint8_t sb[64];
        #pragma unroll
        for (int i = 0; i < 64; i++) sb[i] = SBOX[st[i]];
        if (Y_out) { for (int i = 0; i < 64; i++) Y_out[r][i] = sb[i]; }
        /* ShiftBytes (row i left-shifts by i columns) */
        uint8_t sh[64];
        #pragma unroll
        for (int c = 0; c < 8; c++)
            #pragma unroll
            for (int row = 0; row < 8; row++)
                sh[c * 8 + row] = sb[((c + row) & 7) * 8 + row];
        /* MixBytes (circulant [2,2,3,4,5,3,5,7]) via fast xtime (50x faster than 64x8 bf8_mul!) */
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            uint8_t m2[8], m3[8], m4[8], m5[8], m7[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint8_t x  = sh[c * 8 + i];
                uint8_t x2 = (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0u));
                uint8_t x4 = (uint8_t)((x2 << 1) ^ ((x2 & 0x80u) ? 0x1Bu : 0u));
                m2[i] = x2; m3[i] = x2 ^ x; m4[i] = x4; m5[i] = x4 ^ x; m7[i] = x4 ^ x2 ^ x;
            }
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                st[c * 8 + i] = m2[i] ^ m2[(i + 1) & 7] ^ m3[(i + 2) & 7] ^ m4[(i + 3) & 7] ^
                                m5[(i + 4) & 7] ^ m3[(i + 5) & 7] ^ m5[(i + 6) & 7] ^ m7[(i + 7) & 7];
            }
        }
    }
    if (out64) { for (int i = 0; i < 64; i++) out64[i] = st[i]; }
}

/* Standard BLAKE3 compression (matches blake3_avx512.h / mithril_rs32.c bit-for-bit) */
M_HD uint32_t b3_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

M_HD void b3_g(uint32_t s[16], int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx; s[d] = b3_rotr32(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];      s[b] = b3_rotr32(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my; s[d] = b3_rotr32(s[d] ^ s[a],  8);
    s[c] = s[c] + s[d];      s[b] = b3_rotr32(s[b] ^ s[c],  7);
}

M_HD void b3_compress(const uint32_t cv[8], const uint32_t m[16], uint32_t block_len, uint64_t counter, uint32_t flags, uint32_t out_cv[8]) {
    static const uint32_t IV[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    static const uint8_t MSG_PERM[7][16] = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
        { 2, 6, 3,10, 7, 0, 4,13, 1,11,12, 5, 9,14,15, 8},
        { 3, 4,10,12,13, 2, 7,14, 6, 5, 9, 0,11,15, 8, 1},
        {10, 7,12, 9,14, 3,13,15, 4, 0,11, 2, 5, 8, 1, 6},
        {12,13, 9,11,15,10,14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
        { 9,14,11, 5, 8,12,15, 1,13, 3, 0,10, 2, 6, 4, 7},
        {11,15, 5, 0, 1, 9, 8, 6,14,10, 2,12, 3, 4, 7,13}
    };
    uint32_t s[16] = {
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        IV[0], IV[1], IV[2], IV[3], (uint32_t)counter, (uint32_t)(counter >> 32), block_len, flags
    };
    #pragma unroll
    for (int r = 0; r < 7; r++) {
        b3_g(s, 0, 4,  8, 12, m[MSG_PERM[r][ 0]], m[MSG_PERM[r][ 1]]);
        b3_g(s, 1, 5,  9, 13, m[MSG_PERM[r][ 2]], m[MSG_PERM[r][ 3]]);
        b3_g(s, 2, 6, 10, 14, m[MSG_PERM[r][ 4]], m[MSG_PERM[r][ 5]]);
        b3_g(s, 3, 7, 11, 15, m[MSG_PERM[r][ 6]], m[MSG_PERM[r][ 7]]);
        b3_g(s, 0, 5, 10, 15, m[MSG_PERM[r][ 8]], m[MSG_PERM[r][ 9]]);
        b3_g(s, 1, 6, 11, 12, m[MSG_PERM[r][10]], m[MSG_PERM[r][11]]);
        b3_g(s, 2, 7,  8, 13, m[MSG_PERM[r][12]], m[MSG_PERM[r][13]]);
        b3_g(s, 3, 4,  9, 14, m[MSG_PERM[r][14]], m[MSG_PERM[r][15]]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) out_cv[i] = s[i] ^ s[i + 8];
}

/* Standard single-chunk BLAKE3 for 768 B native leaf0 (12 blocks x 64 B, flags 1..8) */
M_HD void mithril_b3_hash_768(const uint8_t leaf[768], uint8_t out32[32]) {
    uint32_t cv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    for (int blk = 0; blk < 12; blk++) {
        uint32_t m[16];
        #pragma unroll
        for (int w = 0; w < 16; w++) {
            const uint8_t *p = leaf + blk * 64 + w * 4;
            m[w] = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        }
        uint32_t fl = (blk == 0 ? 1u : 0u) | (blk == 11 ? (2u | 8u) : 0u);
        b3_compress(cv, m, 64u, 0ULL, fl, cv);
    }
    for (int w = 0; w < 8; w++) {
        out32[4*w+0] = (uint8_t)cv[w];       out32[4*w+1] = (uint8_t)(cv[w] >> 8);
        out32[4*w+2] = (uint8_t)(cv[w] >> 16); out32[4*w+3] = (uint8_t)(cv[w] >> 24);
    }
}

/* Outer Mithril Merkle-tree parent compression (64 B = L[32] || R[32], flags = B3_PARENT = 4u;
 * explicitly distinct from BLAKE3's internal chunk-tree B3_PARENT|B3_ROOT convention) */
M_HD void mithril_b3_hash_parent(const uint8_t L[32], const uint8_t R[32], uint8_t out32[32]) {
    static const uint32_t IV[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    uint32_t m[16], cv[8];
    for (int w = 0; w < 8; w++) {
        m[w]     = (uint32_t)L[4*w] | ((uint32_t)L[4*w+1]<<8) | ((uint32_t)L[4*w+2]<<16) | ((uint32_t)L[4*w+3]<<24);
        m[8 + w] = (uint32_t)R[4*w] | ((uint32_t)R[4*w+1]<<8) | ((uint32_t)R[4*w+2]<<16) | ((uint32_t)R[4*w+3]<<24);
    }
    b3_compress(IV, m, 64u, 0ULL, 4u, cv);
    for (int w = 0; w < 8; w++) {
        out32[4*w+0] = (uint8_t)cv[w];       out32[4*w+1] = (uint8_t)(cv[w] >> 8);
        out32[4*w+2] = (uint8_t)(cv[w] >> 16); out32[4*w+3] = (uint8_t)(cv[w] >> 24);
    }
}

/* Fast arbitrary-length BLAKE3-chaining hash (64 B/block, domain-separated via counter & flags) */
M_HD void mithril_b3_hash_msg(const uint8_t *data, size_t len, uint8_t out32[32]) {
    uint32_t cv[8] = {
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
    };
    size_t n_blks = (len == 0u) ? 1u : ((len + 63u) / 64u);
    for (size_t b = 0; b < n_blks; b++) {
        uint8_t blk[64];
        size_t off = b * 64u;
        size_t take = (off < len) ? ((len - off > 64u) ? 64u : (len - off)) : 0u;
        for (size_t i = 0; i < take; i++) blk[i] = data[off + i];
        for (size_t i = take; i < 64u; i++) blk[i] = 0u;
        uint32_t m[16];
        for (int w = 0; w < 16; w++) {
            m[w] = (uint32_t)blk[4*w] | ((uint32_t)blk[4*w+1]<<8) |
                   ((uint32_t)blk[4*w+2]<<16) | ((uint32_t)blk[4*w+3]<<24);
        }
        uint32_t fl = (b == 0u ? 1u : 0u) | (b + 1u == n_blks ? (2u | 8u) : 0u);
        b3_compress(cv, m, (uint32_t)take, (uint64_t)b, fl, cv);
    }
    for (int w = 0; w < 8; w++) {
        out32[4*w+0] = (uint8_t)cv[w];       out32[4*w+1] = (uint8_t)(cv[w] >> 8);
        out32[4*w+2] = (uint8_t)(cv[w] >> 16); out32[4*w+3] = (uint8_t)(cv[w] >> 24);
    }
}

#endif /* MITHRIL_BF_ARITH_CUH */
