#ifndef MITHRIL_A3B_BINDING_H
#define MITHRIL_A3B_BINDING_H

/* ============================================================================
 * Mithril A3 Mode B (1,811 B, 193 Private Grøstl-P512 Perms/Sig)
 * End-to-End STARK Public-Statement & Implicit-Wiring Compiler (wl_mode = 4)
 *
 * Self-contained (zero OpenSSL dependency):
 *   - Pure-C SHA-256 & HMAC-SHA256
 *   - Pure-C Keccak-f[1600] / SHAKE256
 *   - Pure-C Grøstl-P512 MMO + Mode B public context mask K_ctx
 *   - Exact A3 164-bit constant-sum rank codec (grostl_sig_v2/rank_codec_c.h)
 *   - Independent public-batch validator (account binding, within-batch leaf
 *     uniqueness, canonical BLAKE3 statement hash, rank decoding)
 *   - Unified prover/verifier Mode B linear-constraint weight compiler:
 *       * Internal wiring edges (192/signer: chain, OTS endpoint tree, wallet tree)
 *       * Padding / domain-mask constraints on all 193 active rows
 *       * Final wallet root boundary on row 192
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "bf_arith.cuh"
#include "mithril_protocol_profile.h"
#include "../grostl_sig_v2/rank_codec_c.h"

#define MITHRIL_A3B_PROFILE_ID   3u
#define MITHRIL_A3B_HASH_MODE    1u /* Mode B: Public-Mask DM-EM 1-perm */
#define MITHRIL_A3B_SELECTOR     ((uint8_t)((MITHRIL_A3B_PROFILE_ID << 4) | MITHRIL_A3B_HASH_MODE))
#define MITHRIL_A3B_PERMS_PER_SIG 193u
#define MITHRIL_A3B_WALLET_H     15u
#define MITHRIL_A3B_DEPTH        7
#define MITHRIL_A3B_CAP          15
#define MITHRIL_A3B_K            125
#define MITHRIL_A3B_U            53
#define MITHRIL_A3B_RANK_BITS    164
#define MITHRIL_A3B_PUB_META_LEN 86u /* selector(1) || leaf_idx(4) || pub_seed(24) || pub_root(25) || salt(32) */
#define MITHRIL_A3B_AUTH_LEN     1811u

#define MITHRIL_A3B_ROLE_CHAIN    1u
#define MITHRIL_A3B_ROLE_ENDPOINT 2u
#define MITHRIL_A3B_ROLE_WALLET   3u

/* ---------------- Pure-C SHA-256 & HMAC-SHA256 ---------------- */
static inline uint32_t a3b_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static inline void a3b_put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}
static inline void a3b_put_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)(v);
}
static inline uint32_t a3b_get_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static void a3b_sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = a3b_get_be32(blk + i * 4);
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = a3b_rotr32(w[i - 15], 7) ^ a3b_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = a3b_rotr32(w[i - 2], 17) ^ a3b_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a=st[0], b=st[1], c=st[2], d=st[3], e=st[4], f=st[5], g=st[6], h=st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = a3b_rotr32(e, 6) ^ a3b_rotr32(e, 11) ^ a3b_rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = a3b_rotr32(a, 2) ^ a3b_rotr32(a, 13) ^ a3b_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
}

static void a3b_sha256(const uint8_t *msg, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    size_t off = 0;
    while (off + 64u <= len) { a3b_sha256_compress(st, msg + off); off += 64u; }
    uint8_t tail[128]; memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem > 0) memcpy(tail, msg + off, rem);
    tail[rem] = 0x80u;
    size_t total_blk = (rem < 56u) ? 64u : 128u;
    uint64_t bitlen = (uint64_t)len * 8u;
    for (int i = 0; i < 8; i++) tail[total_blk - 1u - (size_t)i] = (uint8_t)(bitlen >> (8 * i));
    a3b_sha256_compress(st, tail);
    if (total_blk == 128u) a3b_sha256_compress(st, tail + 64);
    for (int i = 0; i < 8; i++) a3b_put_be32(out + i * 4, st[i]);
}

static void a3b_hmac_sha256(const uint8_t key[32], const uint8_t *msg, size_t len, uint8_t out[32]) {
    uint8_t ipad[64 + 64], opad[64 + 32], inner[32];
    uint8_t *ibuf = (len <= 64u) ? ipad : (uint8_t *)malloc(64u + len);
    for (int i = 0; i < 64; i++) {
        uint8_t kb = (i < 32) ? key[i] : 0u;
        ibuf[i] = kb ^ 0x36u;
        opad[i] = kb ^ 0x5cu;
    }
    if (len > 0) memcpy(ibuf + 64, msg, len);
    a3b_sha256(ibuf, 64u + len, inner);
    if (ibuf != ipad) free(ibuf);
    memcpy(opad + 64, inner, 32);
    a3b_sha256(opad, 96u, out);
}

/* ---------------- Pure-C Keccak-f[1600] & SHAKE256 ---------------- */
static inline uint64_t a3b_rotl64(uint64_t x, int n) { return (x << n) | (x >> (64 - n)); }

static void a3b_keccak_f1600(uint64_t st[25]) {
    static const uint64_t RC[24] = {
        0x0000000000000001ULL,0x0000000000008082ULL,0x800000000000808aULL,0x8000000080008000ULL,
        0x000000000000808bULL,0x0000000080000001ULL,0x8000000080008081ULL,0x8000000000008009ULL,
        0x000000000000008aULL,0x0000000000000088ULL,0x0000000080008009ULL,0x000000008000000aULL,
        0x000000008000808bULL,0x800000000000008bULL,0x8000000000008089ULL,0x8000000000008003ULL,
        0x8000000000008002ULL,0x8000000000000080ULL,0x000000000000800aULL,0x800000008000000aULL,
        0x8000000080008081ULL,0x8000000000008080ULL,0x0000000080000001ULL,0x8000000080008008ULL
    };
    static const int RHO[24] = {1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};
    static const int PI[24]  = {10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};
    for (int r = 0; r < 24; r++) {
        uint64_t C[5], D[5];
        for (int i = 0; i < 5; i++) C[i] = st[i] ^ st[i+5] ^ st[i+10] ^ st[i+15] ^ st[i+20];
        for (int i = 0; i < 5; i++) D[i] = C[(i+4)%5] ^ a3b_rotl64(C[(i+1)%5], 1);
        for (int i = 0; i < 25; i++) st[i] ^= D[i % 5];
        uint64_t t = st[1];
        for (int i = 0; i < 24; i++) { int j = PI[i]; uint64_t tmp = st[j]; st[j] = a3b_rotl64(t, RHO[i]); t = tmp; }
        for (int j = 0; j < 25; j += 5) {
            uint64_t b0=st[j], b1=st[j+1], b2=st[j+2], b3=st[j+3], b4=st[j+4];
            st[j+0] ^= (~b1) & b2; st[j+1] ^= (~b2) & b3; st[j+2] ^= (~b3) & b4;
            st[j+3] ^= (~b4) & b0; st[j+4] ^= (~b0) & b1;
        }
        st[0] ^= RC[r];
    }
}

static void a3b_shake256_xof(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len) {
    uint64_t st[25]; memset(st, 0, sizeof(st));
    const size_t rate = 136u;
    size_t pos = 0;
    while (pos + rate <= in_len) {
        for (size_t i = 0; i < rate; i++) ((uint8_t *)st)[i] ^= in[pos + i];
        a3b_keccak_f1600(st);
        pos += rate;
    }
    size_t rem = in_len - pos;
    for (size_t i = 0; i < rem; i++) ((uint8_t *)st)[i] ^= in[pos + i];
    ((uint8_t *)st)[rem] ^= 0x1Fu;
    ((uint8_t *)st)[rate - 1u] ^= 0x80u;
    a3b_keccak_f1600(st);
    size_t opos = 0;
    while (opos < out_len) {
        size_t take = (out_len - opos < rate) ? (out_len - opos) : rate;
        memcpy(out + opos, (const uint8_t *)st, take);
        opos += take;
        if (opos < out_len) a3b_keccak_f1600(st);
    }
}

/* ---------------- Pure-C Grøstl-P512 MMO + Mode B Public Mask K_ctx ---------------- */
static inline uint8_t a3b_gf256_xtime(uint8_t a) {
    return (uint8_t)((a << 1) ^ ((a & 0x80u) ? 0x1Bu : 0u));
}

static void a3b_grostl_p512_mmo(const uint8_t in64[64], uint8_t out64[64]) {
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
    uint8_t s[64], tmp[64];
    memcpy(s, in64, 64);
    for (int r = 0; r < 10; r++) {
        for (int col = 0; col < 8; col++) s[col * 8] ^= (uint8_t)((col << 4) ^ r);
        for (int i = 0; i < 64; i++) s[i] = SBOX[s[i]];
        for (int row = 0; row < 8; row++)
            for (int col = 0; col < 8; col++)
                tmp[col * 8 + row] = s[((col + row) & 7) * 8 + row];
        for (int col = 0; col < 8; col++) {
            const uint8_t *c = tmp + col * 8;
            uint8_t t1[8], t2[8], t4[8];
            for (int i = 0; i < 8; i++) { t1[i] = c[i]; t2[i] = a3b_gf256_xtime(t1[i]); t4[i] = a3b_gf256_xtime(t2[i]); }
            for (int i = 0; i < 8; i++) {
                uint8_t x0=t2[i], x1=t2[(i+1)&7], x2=(uint8_t)(t2[(i+2)&7]^t1[(i+2)&7]), x3=t4[(i+3)&7];
                uint8_t x4=(uint8_t)(t4[(i+4)&7]^t1[(i+4)&7]), x5=(uint8_t)(t2[(i+5)&7]^t1[(i+5)&7]);
                uint8_t x6=(uint8_t)(t4[(i+6)&7]^t1[(i+6)&7]), x7=(uint8_t)(t4[(i+7)&7]^t2[(i+7)&7]^t1[(i+7)&7]);
                s[col * 8 + i] = (uint8_t)(x0 ^ x1 ^ x2 ^ x3 ^ x4 ^ x5 ^ x6 ^ x7);
            }
        }
    }
    for (int i = 0; i < 64; i++) out64[i] = s[i] ^ in64[i];
}

static inline void a3b_build_prefix64(
    uint8_t out[64], uint8_t role, const uint8_t pub_seed[24],
    uint32_t leaf_idx, uint32_t node_idx, uint16_t step_or_height
) {
    memset(out, 0, 64);
    memcpy(out, "MITHRIL-G512-V1", 15);
    out[15] = 0u;
    out[16] = role;
    out[17] = MITHRIL_A3B_PROFILE_ID;
    out[18] = MITHRIL_A3B_HASH_MODE;
    out[19] = 0u;
    memcpy(out + 20, pub_seed, 24);
    a3b_put_be32(out + 44, leaf_idx);
    a3b_put_be32(out + 48, node_idx);
    a3b_put_be16(out + 52, step_or_height);
}

static inline void a3b_compute_kctx(
    uint8_t role, const uint8_t pub_seed[24],
    uint32_t leaf_idx, uint32_t node_idx, uint16_t step_or_height,
    uint8_t kctx[64]
) {
    uint8_t pref[64], b2[64], p1[64], p2[64];
    a3b_build_prefix64(pref, role, pub_seed, leaf_idx, node_idx, step_or_height);
    a3b_grostl_p512_mmo(pref, p1);
    memcpy(b2, pref, 64);
    b2[19] = 0xA5u;
    a3b_grostl_p512_mmo(b2, p2);
    for (int i = 0; i < 64; i++) kctx[i] = p1[i] ^ p2[i];
}

/* Fast 8x256 64-bit T-table CPU Grøstl-P512 MMO (100% bit-exact with a3b_grostl_p512_mmo, ~7x faster on 1 core!) */
static uint64_t g_a3b_T[8][256];
static int g_a3b_T_ready = 0;

static void a3b_init_grostl_T(void) {
    if (g_a3b_T_ready) return;
    static const uint8_t C[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
    for (int row = 0; row < 8; row++) {
        for (int v = 0; v < 256; v++) {
            uint8_t sb = bf8_grostl_sbox((uint8_t)v);
            uint8_t s2 = a3b_gf256_xtime(sb);
            uint8_t s4 = a3b_gf256_xtime(s2);
            uint8_t m[8];
            m[1] = sb; m[2] = s2; m[3] = (uint8_t)(s2 ^ sb);
            m[4] = s4; m[5] = (uint8_t)(s4 ^ sb);
            m[7] = (uint8_t)(s4 ^ s2 ^ sb);
            uint64_t col = 0ULL;
            for (int r = 0; r < 8; r++) {
                uint8_t coeff = C[(row - r + 8) & 7];
                col |= ((uint64_t)m[coeff]) << (r * 8);
            }
            g_a3b_T[row][v] = col;
        }
    }
    g_a3b_T_ready = 1;
}

static inline void a3b_grostl_p512_mmo_fast(const uint8_t in64[64], uint8_t out64[64]) {
    uint64_t c[8], n[8];
    memcpy(c, in64, 64);
    for (int r = 0; r < 10; r++) {
        for (int j = 0; j < 8; j++) c[j] ^= (uint64_t)((j << 4) ^ r);
        for (int j = 0; j < 8; j++) {
            n[j] = g_a3b_T[0][(c[(j + 0) & 7] >>  0) & 0xFFu]
                 ^ g_a3b_T[1][(c[(j + 1) & 7] >>  8) & 0xFFu]
                 ^ g_a3b_T[2][(c[(j + 2) & 7] >> 16) & 0xFFu]
                 ^ g_a3b_T[3][(c[(j + 3) & 7] >> 24) & 0xFFu]
                 ^ g_a3b_T[4][(c[(j + 4) & 7] >> 32) & 0xFFu]
                 ^ g_a3b_T[5][(c[(j + 5) & 7] >> 40) & 0xFFu]
                 ^ g_a3b_T[6][(c[(j + 6) & 7] >> 48) & 0xFFu]
                 ^ g_a3b_T[7][(c[(j + 7) & 7] >> 56) & 0xFFu];
        }
        for (int j = 0; j < 8; j++) c[j] = n[j];
    }
    uint64_t orig[8];
    memcpy(orig, in64, 64);
    for (int j = 0; j < 8; j++) c[j] ^= orig[j];
    memcpy(out64, c, 64);
}

static inline void a3b_compute_kctx_fast(
    uint8_t role, const uint8_t pub_seed[24],
    uint32_t leaf_idx, uint32_t node_idx, uint16_t step_or_height,
    uint8_t kctx[64]
) {
    uint8_t pref[64], b2[64], p1[64], p2[64];
    a3b_build_prefix64(pref, role, pub_seed, leaf_idx, node_idx, step_or_height);
    a3b_grostl_p512_mmo_fast(pref, p1);
    memcpy(b2, pref, 64);
    b2[19] = 0xA5u;
    a3b_grostl_p512_mmo_fast(b2, p2);
    uint64_t a[8], b[8];
    memcpy(a, p1, 64); memcpy(b, p2, 64);
    for (int j = 0; j < 8; j++) a[j] ^= b[j];
    memcpy(kctx, a, 64);
}

static inline void a3b_derive_account(const uint8_t pub_seed[24], const uint8_t pub_root[25], uint8_t account[32]) {
    uint8_t buf[71];
    memcpy(buf, "MITHRIL-G512-ACCT-V1", 20);
    buf[20] = MITHRIL_A3B_PROFILE_ID;
    buf[21] = MITHRIL_A3B_HASH_MODE;
    memcpy(buf + 22, pub_seed, 24);
    memcpy(buf + 46, pub_root, 25);
    a3b_sha256(buf, sizeof(buf), account);
}

static inline void a3b_derive_chain_start(
    const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t chain_idx, uint8_t start[25]
) {
    uint8_t msg[52], mac[32];
    memcpy(msg, "MITHRIL-G512-SK-V1", 18);
    msg[18] = MITHRIL_A3B_PROFILE_ID;
    msg[19] = MITHRIL_A3B_HASH_MODE;
    memcpy(msg + 20, pub_seed, 24);
    a3b_put_be32(msg + 44, leaf_idx);
    a3b_put_be32(msg + 48, chain_idx);
    a3b_hmac_sha256(sk, msg, sizeof(msg), mac);
    memcpy(start, mac, 25);
}

static inline u256_t a3b_derive_tx_rank(
    const uint8_t genesis[32], const uint8_t account[32],
    const uint8_t pub_seed[24], const uint8_t pub_root[25],
    uint32_t leaf_idx, const uint8_t salt[32],
    const uint8_t *tx_msg, size_t tx_len
) {
    size_t total_len = 20u + 1u + 1u + 32u + 32u + 24u + 25u + 4u + 32u + 4u + tx_len;
    uint8_t stack_buf[512];
    uint8_t *buf = (total_len <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total_len);
    size_t pos = 0;
    memcpy(buf + pos, "MITHRIL-G512-RANK-V1", 20); pos += 20;
    buf[pos++] = MITHRIL_A3B_PROFILE_ID;
    buf[pos++] = MITHRIL_A3B_HASH_MODE;
    memcpy(buf + pos, genesis, 32);  pos += 32;
    memcpy(buf + pos, account, 32);  pos += 32;
    memcpy(buf + pos, pub_seed, 24); pos += 24;
    memcpy(buf + pos, pub_root, 25); pos += 25;
    a3b_put_be32(buf + pos, leaf_idx); pos += 4;
    memcpy(buf + pos, salt, 32);     pos += 32;
    a3b_put_be32(buf + pos, (uint32_t)tx_len); pos += 4;
    if (tx_len > 0) { memcpy(buf + pos, tx_msg, tx_len); pos += tx_len; }
    uint8_t xof[32];
    a3b_shake256_xof(buf, pos, xof, 32);
    if (buf != stack_buf) free(buf);
    return u256_from_msb_bits(xof, MITHRIL_A3B_RANK_BITS);
}

/* ---------------- Public Batch Statement (ONLY Public Inputs — Zero Private Witness!) ---------------- */
typedef struct {
    uint8_t  genesis[32];
    uint32_t n_sigs;
    const uint8_t (*expected_accounts)[32];
    const uint8_t (*pub_metas)[MITHRIL_A3B_PUB_META_LEN];
    const uint8_t * const *tx_msgs;
    const size_t  *tx_lens;
} mithril_a3b_public_batch_t;

typedef struct {
    uint8_t  acct[32];
    uint32_t leaf_idx;
} a3b_acct_leaf_key_t;

static int a3b_cmp_acct_leaf(const void *a, const void *b) {
    const a3b_acct_leaf_key_t *ka = (const a3b_acct_leaf_key_t *)a;
    const a3b_acct_leaf_key_t *kb = (const a3b_acct_leaf_key_t *)b;
    int c = memcmp(ka->acct, kb->acct, 32);
    if (c != 0) return c;
    return (ka->leaf_idx < kb->leaf_idx) ? -1 : ((ka->leaf_idx > kb->leaf_idx) ? 1 : 0);
}

/* Independently validates every public signer entry, enforces within-batch (account, leaf_idx)
 * uniqueness, decodes every 164-bit A3 rank into residuals[n_sigs][128], and computes the
 * canonical 32-byte BLAKE3 statement hash stmt_hash_out. Returns 1 on success, 0 on failure. */
static int mithril_a3b_validate_and_hash_batch(
    const mithril_a3b_public_batch_t *batch,
    uint32_t n_hashes_capacity,
    const rank_codec_t *codec,
    uint8_t (*residuals_out)[128], /* [n_sigs][128] */
    uint8_t stmt_hash_out[32],
    int *err_code
) {
    if (!batch || batch->n_sigs == 0u || (uint64_t)batch->n_sigs * MITHRIL_A3B_PERMS_PER_SIG > (uint64_t)n_hashes_capacity) {
        if (err_code) *err_code = 401;
        return 0;
    }
    a3b_acct_leaf_key_t *keys = (a3b_acct_leaf_key_t *)malloc((size_t)batch->n_sigs * sizeof(a3b_acct_leaf_key_t));
    if (!keys) { if (err_code) *err_code = 402; return 0; }

    /* Compute canonical statement digest via BLAKE3-based Mithril FS hasher */
    mithril_fs_t sh;
    mithril_fs_init(&sh, "MITHRIL-A3B-STMT-V1");
    mithril_fs_absorb(&sh, batch->genesis, 32);
    mithril_fs_absorb(&sh, &batch->n_sigs, 4);

    for (uint32_t i = 0; i < batch->n_sigs; i++) {
        const uint8_t *pm = batch->pub_metas[i];
        if (pm[0] != MITHRIL_A3B_SELECTOR) { free(keys); if (err_code) *err_code = 403; return 0; }
        uint32_t leaf_idx = a3b_get_be32(pm + 1);
        if (leaf_idx >= (1u << MITHRIL_A3B_WALLET_H)) { free(keys); if (err_code) *err_code = 404; return 0; }
        const uint8_t *pub_seed = pm + 5;
        const uint8_t *pub_root = pm + 29;
        const uint8_t *salt     = pm + 54;

        uint8_t derived_acct[32];
        a3b_derive_account(pub_seed, pub_root, derived_acct);
        if (memcmp(derived_acct, batch->expected_accounts[i], 32) != 0) {
            free(keys); if (err_code) *err_code = 405; return 0;
        }
        u256_t rank = a3b_derive_tx_rank(batch->genesis, batch->expected_accounts[i], pub_seed, pub_root,
                                         leaf_idx, salt, batch->tx_msgs[i], batch->tx_lens[i]);
        if (!rank_codec_decode(codec, rank, residuals_out[i])) {
            free(keys); if (err_code) *err_code = 406; return 0;
        }

        memcpy(keys[i].acct, batch->expected_accounts[i], 32);
        keys[i].leaf_idx = leaf_idx;

        uint32_t tlen32 = (uint32_t)batch->tx_lens[i];
        mithril_fs_absorb(&sh, batch->expected_accounts[i], 32);
        mithril_fs_absorb(&sh, pm, MITHRIL_A3B_PUB_META_LEN);
        mithril_fs_absorb(&sh, &tlen32, 4);
        if (batch->tx_lens[i] > 0) mithril_fs_absorb(&sh, batch->tx_msgs[i], batch->tx_lens[i]);
    }

    qsort(keys, batch->n_sigs, sizeof(a3b_acct_leaf_key_t), a3b_cmp_acct_leaf);
    for (uint32_t i = 1; i < batch->n_sigs; i++) {
        if (a3b_cmp_acct_leaf(&keys[i - 1], &keys[i]) == 0) {
            free(keys); if (err_code) *err_code = 407; return 0; /* duplicate (account, leaf_idx) reuse! */
        }
    }
    free(keys);

    /* Finalize 32-byte statement hash */
    bf256_t hfe = mithril_fs_squeeze_fe(&sh, 1u);
    memcpy(stmt_hash_out, &hfe, 32);
    return 1;
}

#ifdef __cplusplus
#include <thread>
#include <vector>
#include <atomic>

static int mithril_a3b_validate_and_hash_batch_mt(
    const mithril_a3b_public_batch_t *batch,
    uint32_t n_hashes_capacity,
    const rank_codec_t *codec,
    uint8_t (*residuals_out)[128],
    uint8_t stmt_hash_out[32],
    int *err_code,
    int n_threads
) {
    if (n_threads <= 1 || !batch || batch->n_sigs < 32u)
        return mithril_a3b_validate_and_hash_batch(batch, n_hashes_capacity, codec, residuals_out, stmt_hash_out, err_code);
    if (batch->n_sigs == 0u || (uint64_t)batch->n_sigs * MITHRIL_A3B_PERMS_PER_SIG > (uint64_t)n_hashes_capacity) {
        if (err_code) *err_code = 401;
        return 0;
    }
    if ((uint32_t)n_threads > batch->n_sigs) n_threads = (int)batch->n_sigs;

    std::vector<a3b_acct_leaf_key_t> keys(batch->n_sigs);
    std::atomic<int> first_err(0);

    auto worker = [&](uint32_t s_beg, uint32_t s_end) {
        for (uint32_t i = s_beg; i < s_end; i++) {
            if (first_err.load(std::memory_order_relaxed) != 0) return;
            const uint8_t *pm = batch->pub_metas[i];
            if (pm[0] != MITHRIL_A3B_SELECTOR) { int z = 0; first_err.compare_exchange_strong(z, 403); return; }
            uint32_t leaf_idx = a3b_get_be32(pm + 1);
            if (leaf_idx >= (1u << MITHRIL_A3B_WALLET_H)) { int z = 0; first_err.compare_exchange_strong(z, 404); return; }
            const uint8_t *pub_seed = pm + 5;
            const uint8_t *pub_root = pm + 29;
            const uint8_t *salt     = pm + 54;

            uint8_t derived_acct[32];
            a3b_derive_account(pub_seed, pub_root, derived_acct);
            if (memcmp(derived_acct, batch->expected_accounts[i], 32) != 0) {
                int z = 0; first_err.compare_exchange_strong(z, 405); return;
            }
            u256_t rank = a3b_derive_tx_rank(batch->genesis, batch->expected_accounts[i], pub_seed, pub_root,
                                             leaf_idx, salt, batch->tx_msgs[i], batch->tx_lens[i]);
            if (!rank_codec_decode(codec, rank, residuals_out[i])) {
                int z = 0; first_err.compare_exchange_strong(z, 406); return;
            }
            memcpy(keys[i].acct, batch->expected_accounts[i], 32);
            keys[i].leaf_idx = leaf_idx;
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(n_threads);
    for (int t = 0; t < n_threads; t++) {
        uint32_t s_beg = (batch->n_sigs * (uint32_t)t) / (uint32_t)n_threads;
        uint32_t s_end = (batch->n_sigs * (uint32_t)(t + 1)) / (uint32_t)n_threads;
        ths.emplace_back(worker, s_beg, s_end);
    }
    for (int t = 0; t < n_threads; t++) ths[t].join();

    int e = first_err.load();
    if (e != 0) { if (err_code) *err_code = e; return 0; }

    qsort(keys.data(), batch->n_sigs, sizeof(a3b_acct_leaf_key_t), a3b_cmp_acct_leaf);
    for (uint32_t i = 1; i < batch->n_sigs; i++) {
        if (a3b_cmp_acct_leaf(&keys[i - 1], &keys[i]) == 0) {
            if (err_code) *err_code = 407;
            return 0;
        }
    }

    mithril_fs_t sh;
    mithril_fs_init(&sh, "MITHRIL-A3B-STMT-V1");
    mithril_fs_absorb(&sh, batch->genesis, 32);
    mithril_fs_absorb(&sh, &batch->n_sigs, 4);
    for (uint32_t i = 0; i < batch->n_sigs; i++) {
        uint32_t tlen32 = (uint32_t)batch->tx_lens[i];
        mithril_fs_absorb(&sh, batch->expected_accounts[i], 32);
        mithril_fs_absorb(&sh, batch->pub_metas[i], MITHRIL_A3B_PUB_META_LEN);
        mithril_fs_absorb(&sh, &tlen32, 4);
        if (batch->tx_lens[i] > 0) mithril_fs_absorb(&sh, batch->tx_msgs[i], batch->tx_lens[i]);
    }
    bf256_t hfe = mithril_fs_squeeze_fe(&sh, 1u);
    memcpy(stmt_hash_out, &hfe, 32);
    return 1;
}
#endif

/* ---------------- Mode B Public Graph & Linear-Constraint Weight Compiler ---------------- */
typedef struct {
    int      src_local; /* -1 if private frontier/sibling, 0..192 if internal perm */
    int      dst_local; /* -1 if final wallet root boundary, 0..192 if internal perm */
    int      dst_slot;  /* 0 = bytes 0..24, 1 = bytes 25..49 */
} a3b_edge_t;

typedef struct {
    uint8_t  role;
    uint32_t leaf_idx;
    uint32_t node_idx;
    uint16_t step_or_height;
} a3b_node_meta_t;

typedef struct {
    int n_perms;
    int n_edges;
    a3b_node_meta_t nodes[MITHRIL_A3B_PERMS_PER_SIG];
    a3b_edge_t      edges[300];
} a3b_sig_topo_t;

static void a3b_compile_frontier_topo_rec(
    uint32_t leaf_idx, int d, int idx, const uint8_t residuals[128],
    int *out_pid, a3b_sig_topo_t *topo
) {
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) { *out_pid = -1; return; }
    if (d == 0) {
        int r = residuals[idx];
        int prev_pid = -1;
        for (int s = MITHRIL_A3B_CAP - r; s < MITHRIL_A3B_CAP; s++) {
            int pid = topo->n_perms++;
            topo->nodes[pid].role = MITHRIL_A3B_ROLE_CHAIN;
            topo->nodes[pid].leaf_idx = leaf_idx;
            topo->nodes[pid].node_idx = (uint32_t)idx;
            topo->nodes[pid].step_or_height = (uint16_t)s;
            if (prev_pid >= 0) {
                a3b_edge_t *e = &topo->edges[topo->n_edges++];
                e->src_local = prev_pid; e->dst_local = pid; e->dst_slot = 0;
            }
            prev_pid = pid;
        }
        *out_pid = prev_pid;
        return;
    }
    int lpid = -1, rpid = -1;
    a3b_compile_frontier_topo_rec(leaf_idx, d - 1, 2 * idx,     residuals, &lpid, topo);
    a3b_compile_frontier_topo_rec(leaf_idx, d - 1, 2 * idx + 1, residuals, &rpid, topo);
    int pid = topo->n_perms++;
    topo->nodes[pid].role = MITHRIL_A3B_ROLE_ENDPOINT;
    topo->nodes[pid].leaf_idx = leaf_idx;
    topo->nodes[pid].node_idx = (uint32_t)idx;
    topo->nodes[pid].step_or_height = (uint16_t)d;
    if (lpid >= 0) {
        a3b_edge_t *e = &topo->edges[topo->n_edges++];
        e->src_local = lpid; e->dst_local = pid; e->dst_slot = 0;
    }
    if (rpid >= 0) {
        a3b_edge_t *e = &topo->edges[topo->n_edges++];
        e->src_local = rpid; e->dst_local = pid; e->dst_slot = 1;
    }
    *out_pid = pid;
}

static void a3b_compile_sig_topology(uint32_t leaf_idx, const uint8_t residuals[128], a3b_sig_topo_t *topo) {
    topo->n_perms = 0;
    topo->n_edges = 0;
    int cur_pid = -1;
    a3b_compile_frontier_topo_rec(leaf_idx, MITHRIL_A3B_DEPTH, 0, residuals, &cur_pid, topo);
    uint32_t node_pos = leaf_idx;
    for (uint32_t h = 1u; h <= MITHRIL_A3B_WALLET_H; h++) {
        int is_right = (int)(node_pos & 1u);
        uint32_t parent_idx = node_pos >> 1;
        int pid = topo->n_perms++;
        topo->nodes[pid].role = MITHRIL_A3B_ROLE_WALLET;
        topo->nodes[pid].leaf_idx = 0u;
        topo->nodes[pid].node_idx = parent_idx;
        topo->nodes[pid].step_or_height = (uint16_t)h;
        a3b_edge_t *e = &topo->edges[topo->n_edges++];
        e->src_local = cur_pid; e->dst_local = pid; e->dst_slot = is_right ? 1 : 0;
        cur_pid = pid;
        node_pos = parent_idx;
    }
    /* Final wallet root boundary on cur_pid == 192 */
    a3b_edge_t *ef = &topo->edges[topo->n_edges++];
    ef->src_local = cur_pid; ef->dst_local = -1; ef->dst_slot = 0;
}

/* Compile all A3 Mode B linear-constraint weights and public RHS S_pub_auth.
 *   - If eq_lo == NULL (PROVER mode): writes full [n_hashes] arrays W_M0, W_M1, W_P0, W_P1, W_O.
 *   - If eq_lo != NULL (VERIFIER mode): collapses directly into [n_hh] arrays W_M0..W_O weighted by eq_lo[h & 127]!
 * Uses exact bf256_mul / bf256_mul_base so prover and verifier agree bit-for-bit. */
static void mithril_a3b_compile_weights(
    const mithril_a3b_public_batch_t *batch,
    const uint8_t (*residuals)[128],
    const bf256_t eq_c[64],
    const bf128_t map_x[256],
    bf256_t alpha_e,
    bf128_t tau,
    const bf256_t *eq_lo, /* NULL for prover ([n_hashes]), non-NULL [128] for verifier ([n_hh]) */
    uint32_t n_hashes,
    bf256_t *W_M0, bf256_t *W_M1, bf256_t *W_P0, bf256_t *W_P1, bf256_t *W_O,
    bf256_t *S_pub_auth_out
) {
    uint32_t out_len = eq_lo ? (n_hashes >> 7) : n_hashes;
    memset(W_M0, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_M1, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_P0, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_P1, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_O,  0, (size_t)out_len * sizeof(bf256_t));

    bf256_t S_pub = bf256_zero();
    bf256_t pow_a = alpha_e;

    for (uint32_t si = 0; si < batch->n_sigs; si++) {
        const uint8_t *pm = batch->pub_metas[si];
        uint32_t leaf_idx = a3b_get_be32(pm + 1);
        const uint8_t *pub_seed = pm + 5;
        const uint8_t *pub_root = pm + 29;
        uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;

        a3b_sig_topo_t topo;
        a3b_compile_sig_topology(leaf_idx, residuals[si], &topo);

        uint8_t kctx[MITHRIL_A3B_PERMS_PER_SIG][64];
        for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
            a3b_compute_kctx(topo.nodes[p].role, pub_seed, topo.nodes[p].leaf_idx,
                             topo.nodes[p].node_idx, topo.nodes[p].step_or_height, kctx[p]);
        }

        /* 1. Internal wiring edges + final wallet root boundary */
        for (int ei = 0; ei < topo.n_edges; ei++) {
            const a3b_edge_t *e = &topo.edges[ei];
            bf256_t w = pow_a;
            pow_a = bf256_mul(pow_a, alpha_e, tau);

            uint32_t hs = base_h + (uint32_t)e->src_local;
            if (eq_lo) {
                uint32_t H = hs >> 7, l = hs & 127u;
                W_O[H] = bf256_add(W_O[H], bf256_mul(w, eq_lo[l], tau));
            } else {
                W_O[hs] = bf256_add(W_O[hs], w);
            }

            if (e->dst_local == -1) {
                /* Final wallet root boundary: O[hs][0..24] == kctx[src][0..24] ^ pub_root[0..24] */
                bf256_t rhs = bf256_zero();
                for (int c = 0; c < 25; c++)
                    rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[kctx[e->src_local][c] ^ pub_root[c]]));
                S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
            } else {
                uint32_t hd = base_h + (uint32_t)e->dst_local;
                int off = (e->dst_slot == 1) ? 25 : 0;
                if (eq_lo) {
                    uint32_t H = hd >> 7, l = hd & 127u;
                    bf256_t wl = bf256_mul(w, eq_lo[l], tau);
                    if (e->dst_slot == 0) W_M0[H] = bf256_add(W_M0[H], wl);
                    else                  W_M1[H] = bf256_add(W_M1[H], wl);
                } else {
                    if (e->dst_slot == 0) W_M0[hd] = bf256_add(W_M0[hd], w);
                    else                  W_M1[hd] = bf256_add(W_M1[hd], w);
                }
                bf256_t rhs = bf256_zero();
                for (int c = 0; c < 25; c++)
                    rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[kctx[e->src_local][c] ^ kctx[e->dst_local][off + c]]));
                S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
            }
        }

        /* 2. Padding & Mode B domain-mask constraints on all 193 active rows */
        for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
            bf256_t w = pow_a;
            pow_a = bf256_mul(pow_a, alpha_e, tau);
            uint32_t hp = base_h + (uint32_t)p;
            int is_chain = (topo.nodes[p].role == MITHRIL_A3B_ROLE_CHAIN);
            if (eq_lo) {
                uint32_t H = hp >> 7, l = hp & 127u;
                bf256_t wl = bf256_mul(w, eq_lo[l], tau);
                if (is_chain) W_P0[H] = bf256_add(W_P0[H], wl);
                W_P1[H] = bf256_add(W_P1[H], wl);
            } else {
                if (is_chain) W_P0[hp] = bf256_add(W_P0[hp], w);
                W_P1[hp] = bf256_add(W_P1[hp], w);
            }
            int c_start = is_chain ? 25 : 50;
            bf256_t rhs = bf256_zero();
            for (int c = c_start; c < 64; c++)
                rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[kctx[p][c]]));
            S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
        }
    }
    *S_pub_auth_out = S_pub;
}

/* ---------------- A3 Mode B Wallet Signer & Witness Generator (for End-to-End Benchmarks) ---------------- */
typedef struct {
    uint8_t  sk[32];
    uint8_t  pub_seed[24];
    uint8_t  root[25];
    uint8_t  account[32];
    uint32_t sub_height;
    uint32_t n_sub_leaves;
    uint8_t *sub_tree; /* [(sub_height+1) * n_sub_leaves * 25] */
    uint8_t  upper_sibs[MITHRIL_A3B_WALLET_H][25];
    uint32_t next_leaf;
} a3b_wallet_t;

static void a3b_hash_chain_step(
    const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t chain_idx, uint16_t step_idx,
    const uint8_t in_w[25], uint8_t out_w[25], uint8_t *in64_out /* optional */
) {
    uint8_t kctx[64], pin[64], y[64];
    a3b_compute_kctx(MITHRIL_A3B_ROLE_CHAIN, pub_seed, leaf_idx, chain_idx, step_idx, kctx);
    memcpy(pin, kctx, 64);
    for (int i = 0; i < 25; i++) pin[i] ^= in_w[i];
    if (in64_out) memcpy(in64_out, pin, 64);
    a3b_grostl_p512_mmo(pin, y);
    for (int i = 0; i < 25; i++) out_w[i] = y[i] ^ kctx[i];
}

static void a3b_hash_node_2to1(
    uint8_t role, const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t node_idx, uint16_t height,
    const uint8_t left[25], const uint8_t right[25], uint8_t out_w[25], uint8_t *in64_out /* optional */
) {
    uint8_t kctx[64], pin[64], y[64];
    a3b_compute_kctx(role, pub_seed, leaf_idx, node_idx, height, kctx);
    memcpy(pin, kctx, 64);
    for (int i = 0; i < 25; i++) pin[i] ^= left[i];
    for (int i = 0; i < 25; i++) pin[25 + i] ^= right[i];
    if (in64_out) memcpy(in64_out, pin, 64);
    a3b_grostl_p512_mmo(pin, y);
    for (int i = 0; i < 25; i++) out_w[i] = y[i] ^ kctx[i];
}

static void a3b_compute_ots_leaf(
    const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t leaf_idx,
    uint8_t chain_vals[128][16][25], uint8_t ep_tree[8][128][25], uint8_t leaf_dig[25]
) {
    for (int c = 0; c < 128; c++) {
        a3b_derive_chain_start(sk, pub_seed, leaf_idx, (uint32_t)c, chain_vals[c][0]);
        for (int s = 0; s < 15; s++)
            a3b_hash_chain_step(pub_seed, leaf_idx, (uint32_t)c, (uint16_t)s, chain_vals[c][s], chain_vals[c][s + 1], NULL);
        memcpy(ep_tree[0][c], chain_vals[c][15], 25);
    }
    for (int h = 1; h <= 7; h++) {
        int cnt = 128 >> h;
        for (int i = 0; i < cnt; i++)
            a3b_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, pub_seed, leaf_idx, (uint32_t)i, (uint16_t)h,
                               ep_tree[h - 1][2 * i], ep_tree[h - 1][2 * i + 1], ep_tree[h][i], NULL);
    }
    memcpy(leaf_dig, ep_tree[7][0], 25);
}

static void a3b_wallet_init(a3b_wallet_t *w, const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t sub_height) {
    memset(w, 0, sizeof(*w));
    memcpy(w->sk, sk, 32); memcpy(w->pub_seed, pub_seed, 24);
    w->sub_height = sub_height;
    w->n_sub_leaves = 1u << sub_height;
    w->sub_tree = (uint8_t *)calloc((size_t)(sub_height + 1u) * w->n_sub_leaves, 25u);

    uint8_t (*cv)[16][25] = (uint8_t (*)[16][25])malloc(128u * 16u * 25u);
    uint8_t (*ep)[128][25] = (uint8_t (*)[128][25])malloc(8u * 128u * 25u);
    for (uint32_t q = 0; q < w->n_sub_leaves; q++) {
        uint8_t ld[25];
        a3b_compute_ots_leaf(sk, pub_seed, q, cv, ep, ld);
        memcpy(w->sub_tree + (size_t)q * 25u, ld, 25);
    }
    free(cv); free(ep);

    for (uint32_t h = 1; h <= sub_height; h++) {
        uint32_t cnt = w->n_sub_leaves >> h;
        const uint8_t *prev = w->sub_tree + (size_t)(h - 1u) * w->n_sub_leaves * 25u;
        uint8_t *cur        = w->sub_tree + (size_t)h * w->n_sub_leaves * 25u;
        for (uint32_t i = 0; i < cnt; i++)
            a3b_hash_node_2to1(MITHRIL_A3B_ROLE_WALLET, pub_seed, 0u, i, (uint16_t)h,
                               prev + (size_t)(2u * i) * 25u, prev + (size_t)(2u * i + 1u) * 25u,
                               cur + (size_t)i * 25u, NULL);
    }
    uint8_t cur_node[25];
    memcpy(cur_node, w->sub_tree + (size_t)sub_height * w->n_sub_leaves * 25u, 25);
    for (uint32_t h = sub_height + 1u; h <= MITHRIL_A3B_WALLET_H; h++) {
        uint8_t sib_in[40], sib_hash[32];
        memcpy(sib_in, "MITHRIL-UPPERSIB", 16);
        memcpy(sib_in + 16, pub_seed, 20);
        a3b_put_be32(sib_in + 36, h);
        a3b_sha256(sib_in, 40, sib_hash);
        memcpy(w->upper_sibs[h - 1u], sib_hash, 25);
        uint8_t nxt[25];
        a3b_hash_node_2to1(MITHRIL_A3B_ROLE_WALLET, pub_seed, 0u, 0u, (uint16_t)h, cur_node, w->upper_sibs[h - 1u], nxt, NULL);
        memcpy(cur_node, nxt, 25);
    }
    memcpy(w->root, cur_node, 25);
    a3b_derive_account(pub_seed, w->root, w->account);
}

static void a3b_wallet_free(a3b_wallet_t *w) { free(w->sub_tree); w->sub_tree = NULL; }

static void a3b_emit_frontier_witness_rec(
    const uint8_t pub_seed[24], uint32_t leaf_idx, int d, int idx, const uint8_t residuals[128],
    const uint8_t chain_vals[128][16][25], const uint8_t ep_tree[8][128][25],
    uint8_t out_word[25], uint8_t (*in64_out)[64], int *p_pos
) {
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) { memcpy(out_word, ep_tree[d][idx], 25); return; }
    if (d == 0) {
        int r = residuals[idx];
        uint8_t cur[25];
        memcpy(cur, chain_vals[idx][MITHRIL_A3B_CAP - r], 25);
        for (int s = MITHRIL_A3B_CAP - r; s < MITHRIL_A3B_CAP; s++) {
            uint8_t nxt[25];
            a3b_hash_chain_step(pub_seed, leaf_idx, (uint32_t)idx, (uint16_t)s, cur, nxt, in64_out[(*p_pos)++]);
            memcpy(cur, nxt, 25);
        }
        memcpy(out_word, cur, 25);
        return;
    }
    uint8_t lv[25], rv[25];
    a3b_emit_frontier_witness_rec(pub_seed, leaf_idx, d - 1, 2 * idx,     residuals, chain_vals, ep_tree, lv, in64_out, p_pos);
    a3b_emit_frontier_witness_rec(pub_seed, leaf_idx, d - 1, 2 * idx + 1, residuals, chain_vals, ep_tree, rv, in64_out, p_pos);
    a3b_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, pub_seed, leaf_idx, (uint32_t)idx, (uint16_t)d, lv, rv, out_word, in64_out[(*p_pos)++]);
}

/* Sign a transaction with the next distinct one-time leaf, emitting:
 *   - pub_meta_out[86] (PUBLIC metadata only!)
 *   - in64_out[193][64] (PRIVATE STARK Grøstl-P512 witness inputs!) */
static void a3b_wallet_sign_and_export_witness(
    a3b_wallet_t *w, const rank_codec_t *codec,
    const uint8_t genesis[32], const uint8_t *tx_msg, size_t tx_len,
    const uint8_t salt[32],
    uint8_t pub_meta_out[MITHRIL_A3B_PUB_META_LEN],
    uint8_t (*in64_out)[64]
) {
    uint32_t q = w->next_leaf++;
    u256_t rank = a3b_derive_tx_rank(genesis, w->account, w->pub_seed, w->root, q, salt, tx_msg, tx_len);
    uint8_t residuals[128];
    rank_codec_decode(codec, rank, residuals);

    uint8_t (*cv)[16][25]  = (uint8_t (*)[16][25])malloc(128u * 16u * 25u);
    uint8_t (*ep)[128][25] = (uint8_t (*)[128][25])malloc(8u * 128u * 25u);
    uint8_t leaf_dig[25];
    a3b_compute_ots_leaf(w->sk, w->pub_seed, q, cv, ep, leaf_dig);

    int p_pos = 0;
    uint8_t cur_node[25];
    a3b_emit_frontier_witness_rec(w->pub_seed, q, MITHRIL_A3B_DEPTH, 0, residuals, cv, ep, cur_node, in64_out, &p_pos);
    free(cv); free(ep);

    uint32_t node_pos = q;
    for (uint32_t h = 1u; h <= MITHRIL_A3B_WALLET_H; h++) {
        uint8_t sib[25];
        if (h - 1u < w->sub_height) {
            uint32_t sidx = (q >> (h - 1u)) ^ 1u;
            const uint8_t *lvl = w->sub_tree + (size_t)(h - 1u) * w->n_sub_leaves * 25u;
            memcpy(sib, lvl + (size_t)sidx * 25u, 25);
        } else {
            memcpy(sib, w->upper_sibs[h - 1u], 25);
        }
        int is_right = (int)(node_pos & 1u);
        uint32_t parent_idx = node_pos >> 1;
        uint8_t nxt[25];
        a3b_hash_node_2to1(MITHRIL_A3B_ROLE_WALLET, w->pub_seed, 0u, parent_idx, (uint16_t)h,
                           is_right ? sib : cur_node, is_right ? cur_node : sib, nxt, in64_out[p_pos++]);
        memcpy(cur_node, nxt, 25);
        node_pos = parent_idx;
    }

    pub_meta_out[0] = MITHRIL_A3B_SELECTOR;
    a3b_put_be32(pub_meta_out + 1, q);
    memcpy(pub_meta_out + 5,  w->pub_seed, 24);
    memcpy(pub_meta_out + 29, w->root, 25);
    memcpy(pub_meta_out + 54, salt, 32);
}

/* ---------------- Phase 3G: Raw 1,811-Byte Signature Support & GPU Prover Plan Compiler ---------------- */
#define MITHRIL_A3B_RAW_WORDS    69u   /* 54 frontier words + 15 wallet siblings */
#define MITHRIL_A3B_RAW_BODY_LEN (MITHRIL_A3B_RAW_WORDS * 25u) /* 1,725 B (+ 86 B pub_meta = 1,811 B) */

typedef struct {
    uint32_t leaf_idx;
    uint32_t node_idx;
    uint16_t step_or_height;
    uint8_t  role;
    uint8_t  pad;
} a3b_gpu_node_t; /* 12 B */

typedef struct {
    uint8_t src_local;
    uint8_t dst_local; /* 255 = final wallet root boundary */
    uint8_t dst_slot;  /* 0 or 1 */
    uint8_t pad;
} a3b_gpu_edge_t; /* 4 B */

typedef struct {
    int16_t src0; /* >= 0: output of local row src0; < 0: raw word (~src0) in 0..68 */
    int16_t src1; /* >= 0: output of local row src1; < 0: raw word (~src1); -32768 = unused (ROLE_CHAIN) */
} a3b_gpu_slot_src_t; /* 4 B */

static void a3b_compile_gpu_plan_rec(
    uint32_t leaf_idx, int d, int idx, const uint8_t residuals[128],
    int *out_src, int *raw_pos, int *n_perms, int *n_edges,
    a3b_gpu_node_t *nodes, a3b_gpu_edge_t *edges, a3b_gpu_slot_src_t *slots
) {
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) {
        int ridx = (*raw_pos)++;
        *out_src = ~ridx;
        return;
    }
    if (d == 0) {
        int r = residuals[idx];
        int cur_src = ~((*raw_pos)++);
        for (int s = MITHRIL_A3B_CAP - r; s < MITHRIL_A3B_CAP; s++) {
            int pid = (*n_perms)++;
            nodes[pid].leaf_idx       = leaf_idx;
            nodes[pid].node_idx       = (uint32_t)idx;
            nodes[pid].step_or_height = (uint16_t)s;
            nodes[pid].role           = MITHRIL_A3B_ROLE_CHAIN;
            nodes[pid].pad            = 0u;
            slots[pid].src0           = (int16_t)cur_src;
            slots[pid].src1           = (int16_t)-32768;
            if (cur_src >= 0) {
                int ei = (*n_edges)++;
                edges[ei].src_local = (uint8_t)cur_src;
                edges[ei].dst_local = (uint8_t)pid;
                edges[ei].dst_slot  = 0u;
                edges[ei].pad       = 0u;
            }
            cur_src = pid;
        }
        *out_src = cur_src;
        return;
    }
    int l_src = 0, r_src = 0;
    a3b_compile_gpu_plan_rec(leaf_idx, d - 1, 2 * idx,     residuals, &l_src, raw_pos, n_perms, n_edges, nodes, edges, slots);
    a3b_compile_gpu_plan_rec(leaf_idx, d - 1, 2 * idx + 1, residuals, &r_src, raw_pos, n_perms, n_edges, nodes, edges, slots);
    int pid = (*n_perms)++;
    nodes[pid].leaf_idx       = leaf_idx;
    nodes[pid].node_idx       = (uint32_t)idx;
    nodes[pid].step_or_height = (uint16_t)d;
    nodes[pid].role           = MITHRIL_A3B_ROLE_ENDPOINT;
    nodes[pid].pad            = 0u;
    slots[pid].src0           = (int16_t)l_src;
    slots[pid].src1           = (int16_t)r_src;
    if (l_src >= 0) {
        int ei = (*n_edges)++;
        edges[ei].src_local = (uint8_t)l_src; edges[ei].dst_local = (uint8_t)pid; edges[ei].dst_slot = 0u; edges[ei].pad = 0u;
    }
    if (r_src >= 0) {
        int ei = (*n_edges)++;
        edges[ei].src_local = (uint8_t)r_src; edges[ei].dst_local = (uint8_t)pid; edges[ei].dst_slot = 1u; edges[ei].pad = 0u;
    }
    *out_src = pid;
}

static void a3b_compile_sig_gpu_plan(
    uint32_t leaf_idx, const uint8_t residuals[128],
    a3b_gpu_node_t nodes[MITHRIL_A3B_PERMS_PER_SIG],
    a3b_gpu_edge_t edges[MITHRIL_A3B_PERMS_PER_SIG],
    a3b_gpu_slot_src_t slots[MITHRIL_A3B_PERMS_PER_SIG]
) {
    int cur_src = 0, raw_pos = 0, n_perms = 0, n_edges = 0;
    a3b_compile_gpu_plan_rec(leaf_idx, MITHRIL_A3B_DEPTH, 0, residuals, &cur_src, &raw_pos, &n_perms, &n_edges, nodes, edges, slots);
    uint32_t node_pos = leaf_idx;
    for (uint32_t h = 1u; h <= MITHRIL_A3B_WALLET_H; h++) {
        int is_right = (int)(node_pos & 1u);
        uint32_t parent_idx = node_pos >> 1;
        int sib_src = ~(raw_pos++);
        int pid = n_perms++;
        nodes[pid].leaf_idx       = 0u;
        nodes[pid].node_idx       = parent_idx;
        nodes[pid].step_or_height = (uint16_t)h;
        nodes[pid].role           = MITHRIL_A3B_ROLE_WALLET;
        nodes[pid].pad            = 0u;
        slots[pid].src0           = (int16_t)(is_right ? sib_src : cur_src);
        slots[pid].src1           = (int16_t)(is_right ? cur_src : sib_src);
        int ei = n_edges++;
        edges[ei].src_local = (uint8_t)cur_src;
        edges[ei].dst_local = (uint8_t)pid;
        edges[ei].dst_slot  = is_right ? 1u : 0u;
        edges[ei].pad       = 0u;
        cur_src  = pid;
        node_pos = parent_idx;
    }
    int ef = n_edges++;
    edges[ef].src_local = (uint8_t)cur_src;
    edges[ef].dst_local = 255u;
    edges[ef].dst_slot  = 0u;
    edges[ef].pad       = 0u;
}

static void a3b_emit_raw_frontier_rec(
    int d, int idx, const uint8_t residuals[128],
    const uint8_t chain_vals[128][16][25], const uint8_t ep_tree[8][128][25],
    uint8_t *raw_body, int *raw_pos
) {
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) {
        memcpy(raw_body + (size_t)((*raw_pos)++) * 25u, ep_tree[d][idx], 25u);
        return;
    }
    if (d == 0) {
        int r = residuals[idx];
        memcpy(raw_body + (size_t)((*raw_pos)++) * 25u, chain_vals[idx][MITHRIL_A3B_CAP - r], 25u);
        return;
    }
    a3b_emit_raw_frontier_rec(d - 1, 2 * idx,     residuals, chain_vals, ep_tree, raw_body, raw_pos);
    a3b_emit_raw_frontier_rec(d - 1, 2 * idx + 1, residuals, chain_vals, ep_tree, raw_body, raw_pos);
}

/* Sign a transaction emitting ONLY the exact 1,811-byte raw A3 Mode B wire signature
 * (86 B pub_meta + 1,725 B raw_body = 54 frontier words + 15 wallet siblings)! */
static void a3b_wallet_sign_raw_1811(
    a3b_wallet_t *w, const rank_codec_t *codec,
    const uint8_t genesis[32], const uint8_t *tx_msg, size_t tx_len,
    const uint8_t salt[32],
    uint8_t pub_meta_out[MITHRIL_A3B_PUB_META_LEN],
    uint8_t raw_body_out[MITHRIL_A3B_RAW_BODY_LEN]
) {
    uint32_t q = w->next_leaf++;
    u256_t rank = a3b_derive_tx_rank(genesis, w->account, w->pub_seed, w->root, q, salt, tx_msg, tx_len);
    uint8_t residuals[128];
    rank_codec_decode(codec, rank, residuals);

    uint8_t (*cv)[16][25]  = (uint8_t (*)[16][25])malloc(128u * 16u * 25u);
    uint8_t (*ep)[128][25] = (uint8_t (*)[128][25])malloc(8u * 128u * 25u);
    uint8_t leaf_dig[25];
    a3b_compute_ots_leaf(w->sk, w->pub_seed, q, cv, ep, leaf_dig);

    int raw_pos = 0;
    a3b_emit_raw_frontier_rec(MITHRIL_A3B_DEPTH, 0, residuals, cv, ep, raw_body_out, &raw_pos);
    free(cv); free(ep);

    for (uint32_t h = 1u; h <= MITHRIL_A3B_WALLET_H; h++) {
        uint8_t *dst = raw_body_out + (size_t)(raw_pos++) * 25u;
        if (h - 1u < w->sub_height) {
            uint32_t sidx = (q >> (h - 1u)) ^ 1u;
            const uint8_t *lvl = w->sub_tree + (size_t)(h - 1u) * w->n_sub_leaves * 25u;
            memcpy(dst, lvl + (size_t)sidx * 25u, 25u);
        } else {
            memcpy(dst, w->upper_sibs[h - 1u], 25u);
        }
    }

    pub_meta_out[0] = MITHRIL_A3B_SELECTOR;
    a3b_put_be32(pub_meta_out + 1, q);
    memcpy(pub_meta_out + 5,  w->pub_seed, 24);
    memcpy(pub_meta_out + 29, w->root, 25);
    memcpy(pub_meta_out + 54, salt, 32);
}

#ifdef __cplusplus
#include <thread>
#include <vector>

/* Fast T-table (+ optional multi-core) CPU verifier weight compiler (100% bit-exact with mithril_a3b_compile_weights!) */
static void mithril_a3b_compile_weights_fast(
    const mithril_a3b_public_batch_t *batch,
    const uint8_t (*residuals)[128],
    const bf256_t eq_c[64],
    const bf128_t map_x[256],
    bf256_t alpha_e,
    bf128_t tau,
    const bf256_t *eq_lo, /* [128] verifier mode */
    uint32_t n_hashes,
    bf256_t *W_M0, bf256_t *W_M1, bf256_t *W_P0, bf256_t *W_P1, bf256_t *W_O,
    bf256_t *S_pub_auth_out,
    int n_threads
) {
    a3b_init_grostl_T();
    const uint32_t n_hh = n_hashes >> 7;
    memset(W_M0, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_M1, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_P0, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_P1, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_O,  0, (size_t)n_hh * sizeof(bf256_t));

    /* Precompute alpha_e^(1 + si * 386) so signers can be compiled in parallel! */
    bf256_t a386 = bf256_one(), ap = alpha_e;
    uint32_t e = 2u * MITHRIL_A3B_PERMS_PER_SIG;
    while (e) { if (e & 1u) a386 = bf256_mul(a386, ap, tau); ap = bf256_sq(ap, tau); e >>= 1; }
    std::vector<bf256_t> sig_a0(batch->n_sigs);
    bf256_t cur_a = alpha_e;
    for (uint32_t si = 0; si < batch->n_sigs; si++) { sig_a0[si] = cur_a; cur_a = bf256_mul(cur_a, a386, tau); }

    if (n_threads < 1) n_threads = 1;
    if ((uint32_t)n_threads > batch->n_sigs) n_threads = (int)batch->n_sigs;

    auto worker = [&](uint32_t s_beg, uint32_t s_end,
                      bf256_t *lM0, bf256_t *lM1, bf256_t *lP0, bf256_t *lP1, bf256_t *lO, bf256_t *lS) {
        bf256_t S_pub = bf256_zero();
        for (uint32_t si = s_beg; si < s_end; si++) {
            const uint8_t *pm = batch->pub_metas[si];
            uint32_t leaf_idx = a3b_get_be32(pm + 1);
            const uint8_t *pub_seed = pm + 5;
            const uint8_t *pub_root = pm + 29;
            uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;

            a3b_sig_topo_t topo;
            a3b_compile_sig_topology(leaf_idx, residuals[si], &topo);

            uint8_t kctx[MITHRIL_A3B_PERMS_PER_SIG][64];
            for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
                a3b_compute_kctx_fast(topo.nodes[p].role, pub_seed, topo.nodes[p].leaf_idx,
                                      topo.nodes[p].node_idx, topo.nodes[p].step_or_height, kctx[p]);
            }

            bf256_t pow_a = sig_a0[si];
            for (int ei = 0; ei < topo.n_edges; ei++) {
                const a3b_edge_t *ed = &topo.edges[ei];
                bf256_t w = pow_a;
                pow_a = bf256_mul(pow_a, alpha_e, tau);
                uint32_t hs = base_h + (uint32_t)ed->src_local;
                uint32_t Hs = hs >> 7, ls = hs & 127u;
                lO[Hs] = bf256_add(lO[Hs], bf256_mul(w, eq_lo[ls], tau));

                if (ed->dst_local == -1) {
                    bf256_t rhs = bf256_zero();
                    for (int c = 0; c < 25; c++)
                        rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[kctx[ed->src_local][c] ^ pub_root[c]]));
                    S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
                } else {
                    uint32_t hd = base_h + (uint32_t)ed->dst_local;
                    int off = (ed->dst_slot == 1) ? 25 : 0;
                    uint32_t Hd = hd >> 7, ld = hd & 127u;
                    bf256_t wl = bf256_mul(w, eq_lo[ld], tau);
                    if (ed->dst_slot == 0) lM0[Hd] = bf256_add(lM0[Hd], wl);
                    else                   lM1[Hd] = bf256_add(lM1[Hd], wl);
                    bf256_t rhs = bf256_zero();
                    for (int c = 0; c < 25; c++)
                        rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[kctx[ed->src_local][c] ^ kctx[ed->dst_local][off + c]]));
                    S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
                }
            }
            for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
                bf256_t w = pow_a;
                pow_a = bf256_mul(pow_a, alpha_e, tau);
                uint32_t hp = base_h + (uint32_t)p;
                int is_chain = (topo.nodes[p].role == MITHRIL_A3B_ROLE_CHAIN);
                uint32_t Hp = hp >> 7, lp = hp & 127u;
                bf256_t wl = bf256_mul(w, eq_lo[lp], tau);
                if (is_chain) lP0[Hp] = bf256_add(lP0[Hp], wl);
                lP1[Hp] = bf256_add(lP1[Hp], wl);
                int c_start = is_chain ? 25 : 50;
                bf256_t rhs = bf256_zero();
                for (int c = c_start; c < 64; c++)
                    rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[kctx[p][c]]));
                S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
            }
        }
        *lS = S_pub;
    };

    if (n_threads == 1) {
        worker(0u, batch->n_sigs, W_M0, W_M1, W_P0, W_P1, W_O, S_pub_auth_out);
        return;
    }

    std::vector<std::vector<bf256_t>> tW(n_threads, std::vector<bf256_t>((size_t)5u * n_hh, bf256_zero()));
    std::vector<bf256_t> tS(n_threads, bf256_zero());
    std::vector<std::thread> ths;
    ths.reserve(n_threads);
    for (int t = 0; t < n_threads; t++) {
        uint32_t s_beg = (batch->n_sigs * (uint32_t)t) / (uint32_t)n_threads;
        uint32_t s_end = (batch->n_sigs * (uint32_t)(t + 1)) / (uint32_t)n_threads;
        bf256_t *base = tW[t].data();
        ths.emplace_back(worker, s_beg, s_end,
                         base + 0u * n_hh, base + 1u * n_hh, base + 2u * n_hh, base + 3u * n_hh, base + 4u * n_hh, &tS[t]);
    }
    bf256_t S_tot = bf256_zero();
    for (int t = 0; t < n_threads; t++) {
        ths[t].join();
        S_tot = bf256_add(S_tot, tS[t]);
        const bf256_t *base = tW[t].data();
        for (uint32_t H = 0; H < n_hh; H++) {
            W_M0[H] = bf256_add(W_M0[H], base[0u * n_hh + H]);
            W_M1[H] = bf256_add(W_M1[H], base[1u * n_hh + H]);
            W_P0[H] = bf256_add(W_P0[H], base[2u * n_hh + H]);
            W_P1[H] = bf256_add(W_P1[H], base[3u * n_hh + H]);
            W_O[H]  = bf256_add(W_O[H],  base[4u * n_hh + H]);
        }
    }
    *S_pub_auth_out = S_tot;
}
#endif

/* ============================================================================
 * A3 DIRECT (Profile 3, Hash Mode 4, Selector 0x34 — 0 Public Grøstl Masks!)
 * ============================================================================
 * Preserves the exact 1,811-byte authorization (86 B pub_meta + 1,725 B body)
 * and 193 private Grøstl-P512 permutations per signer, while eliminating ALL
 * 386 public Grøstl mask permutations per signer via direct 14-byte binary
 * addressing (88-bit wallet namespace || BE24((global_ordinal << 2) | 1)) and
 * 39-byte unary addressing (full 24-byte pub_seed + leaf/chain/step + 0x02).
 *
 * Original Mode B (wl_mode = 4, selector 0x31) above is preserved untouched
 * as a regression baseline.
 */
#define MITHRIL_A3D_PROFILE_ID   3u
#define MITHRIL_A3D_HASH_MODE    4u
#define MITHRIL_A3D_SELECTOR     ((uint8_t)((MITHRIL_A3D_PROFILE_ID << 4) | MITHRIL_A3D_HASH_MODE)) /* 0x34 */

static inline uint32_t a3d_binary_ordinal(uint8_t role, uint32_t leaf_idx, uint32_t pos, uint16_t height) {
    if (role == MITHRIL_A3B_ROLE_WALLET) {
        /* height = 1..15 -> level = 15 - height (0..14), id = (1 << level) + pos (1..32,767) */
        uint32_t level = MITHRIL_A3B_WALLET_H - (uint32_t)height;
        return (1u << level) + pos;
    } else {
        /* MITHRIL_A3B_ROLE_ENDPOINT: height = 1..7 -> level = 22 - height (15..21),
         * local_width = 1 << (7 - height), x = leaf_idx * local_width + pos, id = (1 << level) + x */
        uint32_t level = (MITHRIL_A3B_WALLET_H + MITHRIL_A3B_DEPTH) - (uint32_t)height;
        uint32_t local_width = 1u << (MITHRIL_A3B_DEPTH - (uint32_t)height);
        return (1u << level) + leaf_idx * local_width + pos;
    }
}

/* Exact byte-for-byte A3 Direct 64-byte public address block (0 Grøstl perms!):
 * - Unary (CHAIN):    [0..24]=0, [25]=1, [26]=3, [27]=4, [28]=0, [29..52]=pub_seed[24],
 *                     [53..56]=BE32(leaf), [57..60]=BE32(chain), [61]=0, [62]=step, [63]=0x02
 * - Binary (END/WAL): [0..49]=0, [50..60]=pub_seed[0..10], [61..63]=BE24((ordinal << 2) | 1) */
static inline void a3d_build_public_ctx64(
    uint8_t role, const uint8_t pub_seed[24],
    uint32_t leaf_idx, uint32_t node_idx, uint16_t step_or_height,
    uint8_t out[64]
) {
    memset(out, 0, 64);
    if (role == MITHRIL_A3B_ROLE_CHAIN) {
        out[25] = MITHRIL_A3B_ROLE_CHAIN;
        out[26] = MITHRIL_A3D_PROFILE_ID;
        out[27] = MITHRIL_A3D_HASH_MODE;
        out[28] = 0u;
        memcpy(out + 29, pub_seed, 24);
        a3b_put_be32(out + 53, leaf_idx);
        a3b_put_be32(out + 57, node_idx);
        out[61] = 0u;
        out[62] = (uint8_t)step_or_height;
        out[63] = 0x02u;
    } else {
        memcpy(out + 50, pub_seed, 11);
        uint32_t ord = a3d_binary_ordinal(role, leaf_idx, node_idx, step_or_height);
        uint32_t tail = (ord << 2) | 1u;
        out[61] = (uint8_t)((tail >> 16) & 0xFFu);
        out[62] = (uint8_t)((tail >> 8)  & 0xFFu);
        out[63] = (uint8_t)(tail         & 0xFFu);
    }
}

static inline void a3d_derive_account(const uint8_t pub_seed[24], const uint8_t pub_root[25], uint8_t account[32]) {
    uint8_t buf[71];
    memcpy(buf, "MITHRIL-G512-ACCT-V1", 20);
    buf[20] = MITHRIL_A3D_PROFILE_ID;
    buf[21] = MITHRIL_A3D_HASH_MODE;
    memcpy(buf + 22, pub_seed, 24);
    memcpy(buf + 46, pub_root, 25);
    a3b_sha256(buf, sizeof(buf), account);
}

static inline void a3d_derive_chain_start(
    const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t chain_idx, uint8_t start[25]
) {
    uint8_t msg[52], mac[32];
    memcpy(msg, "MITHRIL-G512-SK-V1", 18);
    msg[18] = MITHRIL_A3D_PROFILE_ID;
    msg[19] = MITHRIL_A3D_HASH_MODE;
    memcpy(msg + 20, pub_seed, 24);
    a3b_put_be32(msg + 44, leaf_idx);
    a3b_put_be32(msg + 48, chain_idx);
    a3b_hmac_sha256(sk, msg, sizeof(msg), mac);
    memcpy(start, mac, 25);
}

static inline u256_t a3d_derive_tx_rank(
    const uint8_t genesis[32], const uint8_t account[32],
    const uint8_t pub_seed[24], const uint8_t pub_root[25],
    uint32_t leaf_idx, const uint8_t salt[32],
    const uint8_t *tx_msg, size_t tx_len
) {
    size_t total_len = 20u + 1u + 1u + 32u + 32u + 24u + 25u + 4u + 32u + 4u + tx_len;
    uint8_t stack_buf[512];
    uint8_t *buf = (total_len <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total_len);
    size_t pos = 0;
    memcpy(buf + pos, "MITHRIL-G512-RANK-V1", 20); pos += 20;
    buf[pos++] = MITHRIL_A3D_PROFILE_ID;
    buf[pos++] = MITHRIL_A3D_HASH_MODE;
    memcpy(buf + pos, genesis, 32);  pos += 32;
    memcpy(buf + pos, account, 32);  pos += 32;
    memcpy(buf + pos, pub_seed, 24); pos += 24;
    memcpy(buf + pos, pub_root, 25); pos += 25;
    a3b_put_be32(buf + pos, leaf_idx); pos += 4;
    memcpy(buf + pos, salt, 32);     pos += 32;
    a3b_put_be32(buf + pos, (uint32_t)tx_len); pos += 4;
    if (tx_len > 0) { memcpy(buf + pos, tx_msg, tx_len); pos += tx_len; }
    uint8_t xof[32];
    a3b_shake256_xof(buf, pos, xof, 32);
    if (buf != stack_buf) free(buf);
    return u256_from_msb_bits(xof, MITHRIL_A3B_RANK_BITS);
}

static inline void a3d_hash_chain_step(
    const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t chain_idx, uint16_t step_idx,
    const uint8_t in_word[25], uint8_t out_word[25], uint8_t in64_out[64]
) {
    uint8_t in64[64], out64[64];
    a3d_build_public_ctx64(MITHRIL_A3B_ROLE_CHAIN, pub_seed, leaf_idx, chain_idx, step_idx, in64);
    memcpy(in64, in_word, 25);
    if (in64_out) memcpy(in64_out, in64, 64);
    a3b_grostl_p512_mmo_fast(in64, out64);
    memcpy(out_word, out64, 25);
}

static inline void a3d_hash_node_2to1(
    uint8_t role, const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t node_idx, uint16_t height,
    const uint8_t left[25], const uint8_t right[25], uint8_t out_word[25], uint8_t in64_out[64]
) {
    uint8_t in64[64], out64[64];
    a3d_build_public_ctx64(role, pub_seed, leaf_idx, node_idx, height, in64);
    memcpy(in64, left, 25);
    memcpy(in64 + 25, right, 25);
    if (in64_out) memcpy(in64_out, in64, 64);
    a3b_grostl_p512_mmo_fast(in64, out64);
    memcpy(out_word, out64, 25);
}

static void a3d_wallet_init(a3b_wallet_t *w, const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t sub_height) {
    a3b_init_grostl_T();
    memset(w, 0, sizeof(*w));
    memcpy(w->sk, sk, 32);
    memcpy(w->pub_seed, pub_seed, 24);
    w->sub_height = sub_height;
    w->n_sub_leaves = 1u << sub_height;
    w->next_leaf = 0u;
    w->sub_tree = (uint8_t *)calloc((size_t)(sub_height + 1u) * w->n_sub_leaves, 25u);

    for (uint32_t lf = 0; lf < w->n_sub_leaves; lf++) {
        uint8_t layer[128][25];
        for (int ci = 0; ci < 128; ci++) {
            uint8_t cur[25], nxt[25];
            a3d_derive_chain_start(sk, pub_seed, lf, (uint32_t)ci, cur);
            for (int st = 0; st < 15; st++) {
                a3d_hash_chain_step(pub_seed, lf, (uint32_t)ci, (uint16_t)st, cur, nxt, NULL);
                memcpy(cur, nxt, 25);
            }
            memcpy(layer[ci], cur, 25);
        }
        int cur_w = 128;
        for (int h = 1; h <= (int)MITHRIL_A3B_DEPTH; h++) {
            for (int i = 0; i < cur_w / 2; i++) {
                uint8_t p[25];
                a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, pub_seed, lf, (uint32_t)i, (uint16_t)h,
                                   layer[2 * i], layer[2 * i + 1], p, NULL);
                memcpy(layer[i], p, 25);
            }
            cur_w /= 2;
        }
        memcpy(w->sub_tree + (size_t)lf * 25u, layer[0], 25);
    }

    for (uint32_t h = 1; h <= sub_height; h++) {
        uint32_t cnt = w->n_sub_leaves >> h;
        const uint8_t *prev = w->sub_tree + (size_t)(h - 1u) * w->n_sub_leaves * 25u;
        uint8_t *cur        = w->sub_tree + (size_t)h * w->n_sub_leaves * 25u;
        for (uint32_t i = 0; i < cnt; i++) {
            a3d_hash_node_2to1(MITHRIL_A3B_ROLE_WALLET, pub_seed, 0u, i, (uint16_t)h,
                               prev + (size_t)(2u * i) * 25u, prev + (size_t)(2u * i + 1u) * 25u,
                               cur + (size_t)i * 25u, NULL);
        }
    }

    uint8_t cur_node[25];
    memcpy(cur_node, w->sub_tree + (size_t)sub_height * w->n_sub_leaves * 25u, 25);
    for (uint32_t h = sub_height + 1u; h <= MITHRIL_A3B_WALLET_H; h++) {
        uint8_t seed_msg[48], digest[32];
        memcpy(seed_msg, "MITHRIL-A3D-UPPERSIB", 20);
        memcpy(seed_msg + 20, pub_seed, 24);
        a3b_put_be32(seed_msg + 44, h);
        a3b_sha256(seed_msg, sizeof(seed_msg), digest);
        memcpy(w->upper_sibs[h - 1u], digest, 25);
        uint8_t nxt[25];
        a3d_hash_node_2to1(MITHRIL_A3B_ROLE_WALLET, pub_seed, 0u, 0u, (uint16_t)h, cur_node, w->upper_sibs[h - 1u], nxt, NULL);
        memcpy(cur_node, nxt, 25);
    }
    memcpy(w->root, cur_node, 25);
    a3d_derive_account(w->pub_seed, w->root, w->account);
}

static void a3d_sign_raw_rec(
    const a3b_wallet_t *w, uint32_t leaf_idx, int d, int idx, const uint8_t residuals[128],
    uint8_t raw_body_out[MITHRIL_A3B_RAW_BODY_LEN], uint32_t *raw_pos, uint8_t out_word[25]
) {
    if (d == 0) {
        uint8_t cur[25], nxt[25];
        a3d_derive_chain_start(w->sk, w->pub_seed, leaf_idx, (uint32_t)idx, cur);
        int start_step = 15 - (int)residuals[idx];
        for (int st = 0; st < start_step; st++) {
            a3d_hash_chain_step(w->pub_seed, leaf_idx, (uint32_t)idx, (uint16_t)st, cur, nxt, NULL);
            memcpy(cur, nxt, 25);
        }
        memcpy(raw_body_out + (size_t)(*raw_pos) * 25u, cur, 25);
        (*raw_pos)++;
        for (int st = start_step; st < 15; st++) {
            a3d_hash_chain_step(w->pub_seed, leaf_idx, (uint32_t)idx, (uint16_t)st, cur, nxt, NULL);
            memcpy(cur, nxt, 25);
        }
        memcpy(out_word, cur, 25);
        return;
    }
    int leaf_start = idx << d, leaf_end = (idx + 1) << d;
    int any = 0;
    for (int ci = leaf_start; ci < leaf_end; ci++) if (residuals[ci] > 0) { any = 1; break; }
    if (!any) {
        uint8_t layer[128][25];
        for (int ci = leaf_start; ci < leaf_end; ci++) {
            uint8_t cur[25], nxt[25];
            a3d_derive_chain_start(w->sk, w->pub_seed, leaf_idx, (uint32_t)ci, cur);
            for (int st = 0; st < 15; st++) {
                a3d_hash_chain_step(w->pub_seed, leaf_idx, (uint32_t)ci, (uint16_t)st, cur, nxt, NULL);
                memcpy(cur, nxt, 25);
            }
            memcpy(layer[ci - leaf_start], cur, 25);
        }
        int cur_w = 1 << d;
        for (int h = 1; h <= d; h++) {
            for (int i = 0; i < cur_w / 2; i++) {
                uint8_t p[25];
                a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, w->pub_seed, leaf_idx, (uint32_t)((idx << (d - h)) + i),
                                   (uint16_t)h, layer[2 * i], layer[2 * i + 1], p, NULL);
                memcpy(layer[i], p, 25);
            }
            cur_w /= 2;
        }
        memcpy(out_word, layer[0], 25);
        memcpy(raw_body_out + (size_t)(*raw_pos) * 25u, out_word, 25);
        (*raw_pos)++;
        return;
    }
    uint8_t lv[25], rv[25];
    a3d_sign_raw_rec(w, leaf_idx, d - 1, 2 * idx,     residuals, raw_body_out, raw_pos, lv);
    a3d_sign_raw_rec(w, leaf_idx, d - 1, 2 * idx + 1, residuals, raw_body_out, raw_pos, rv);
    a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, w->pub_seed, leaf_idx, (uint32_t)idx, (uint16_t)d, lv, rv, out_word, NULL);
}

static void a3d_wallet_sign_raw_1811(
    a3b_wallet_t *w, const rank_codec_t *codec, const uint8_t genesis[32],
    const uint8_t *tx_msg, size_t tx_len, const uint8_t salt[32],
    uint8_t pub_meta_out[MITHRIL_A3B_PUB_META_LEN],
    uint8_t raw_body_out[MITHRIL_A3B_RAW_BODY_LEN]
) {
    uint32_t leaf_idx = w->next_leaf++;
    u256_t rank = a3d_derive_tx_rank(genesis, w->account, w->pub_seed, w->root, leaf_idx, salt, tx_msg, tx_len);
    uint8_t residuals[128];
    rank_codec_decode(codec, rank, residuals);

    uint32_t raw_pos = 0u;
    uint8_t ep_root[25];
    a3d_sign_raw_rec(w, leaf_idx, MITHRIL_A3B_DEPTH, 0, residuals, raw_body_out, &raw_pos, ep_root);
    for (uint32_t h = 1; h <= MITHRIL_A3B_WALLET_H; h++) {
        uint8_t sib[25];
        if (h <= w->sub_height) {
            uint32_t sib_pos = (leaf_idx >> (h - 1u)) ^ 1u;
            const uint8_t *lvl = w->sub_tree + (size_t)(h - 1u) * w->n_sub_leaves * 25u;
            memcpy(sib, lvl + (size_t)sib_pos * 25u, 25);
        } else {
            memcpy(sib, w->upper_sibs[h - 1u], 25);
        }
        memcpy(raw_body_out + (size_t)(raw_pos++) * 25u, sib, 25);
    }
    pub_meta_out[0] = MITHRIL_A3D_SELECTOR;
    a3b_put_be32(pub_meta_out + 1, leaf_idx);
    memcpy(pub_meta_out + 5,  w->pub_seed, 24);
    memcpy(pub_meta_out + 29, w->root,     25);
    memcpy(pub_meta_out + 54, salt,        32);
}

static inline void a3d_hash_signer_record(
    const uint8_t expected_acct[32], const uint8_t pub_meta[MITHRIL_A3B_PUB_META_LEN],
    const uint8_t *tx_msg, size_t tx_len, uint8_t out32[32]
) {
    size_t total = 32u + MITHRIL_A3B_PUB_META_LEN + 4u + tx_len;
    uint8_t stack_buf[512];
    uint8_t *buf = (total <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total);
    memcpy(buf, expected_acct, 32);
    memcpy(buf + 32, pub_meta, MITHRIL_A3B_PUB_META_LEN);
    uint32_t tlen32 = (uint32_t)tx_len;
    memcpy(buf + 32 + MITHRIL_A3B_PUB_META_LEN, &tlen32, 4);
    if (tx_len > 0) memcpy(buf + 36 + MITHRIL_A3B_PUB_META_LEN, tx_msg, tx_len);
    mithril_b3_hash_msg(buf, total, out32);
    if (buf != stack_buf) free(buf);
}

static inline void a3d_finalize_stmt_hash_b3(
    const uint8_t genesis[32], uint32_t n_sigs, const uint8_t *sig_digests, uint8_t stmt_hash_out[32]
) {
    size_t total = 21u + 32u + 4u + (size_t)n_sigs * 32u;
    uint8_t *buf = (uint8_t *)malloc(total);
    memcpy(buf, "MITHRIL-A3D-STMT-B3V1", 21);
    memcpy(buf + 21, genesis, 32);
    memcpy(buf + 53, &n_sigs, 4);
    memcpy(buf + 57, sig_digests, (size_t)n_sigs * 32u);
    mithril_b3_hash_msg(buf, total, stmt_hash_out);
    free(buf);
}

static int mithril_a3d_validate_and_hash_batch(
    const mithril_a3b_public_batch_t *batch,
    uint32_t n_hashes_capacity,
    const rank_codec_t *codec,
    uint8_t (*residuals_out)[128],
    uint8_t stmt_hash_out[32],
    int *err_code
) {
    if (!batch || batch->n_sigs == 0u || (uint64_t)batch->n_sigs * MITHRIL_A3B_PERMS_PER_SIG > (uint64_t)n_hashes_capacity) {
        if (err_code) *err_code = 401;
        return 0;
    }
    a3b_acct_leaf_key_t *keys = (a3b_acct_leaf_key_t *)malloc((size_t)batch->n_sigs * sizeof(a3b_acct_leaf_key_t));
    uint8_t *sig_digs = (uint8_t *)malloc((size_t)batch->n_sigs * 32u);
    if (!keys || !sig_digs) { free(keys); free(sig_digs); if (err_code) *err_code = 402; return 0; }

    for (uint32_t i = 0; i < batch->n_sigs; i++) {
        const uint8_t *pm = batch->pub_metas[i];
        if (pm[0] != MITHRIL_A3D_SELECTOR) { free(keys); free(sig_digs); if (err_code) *err_code = 403; return 0; }
        uint32_t leaf_idx = a3b_get_be32(pm + 1);
        if (leaf_idx >= (1u << MITHRIL_A3B_WALLET_H)) { free(keys); free(sig_digs); if (err_code) *err_code = 404; return 0; }
        const uint8_t *pub_seed = pm + 5;
        const uint8_t *pub_root = pm + 29;
        const uint8_t *salt     = pm + 54;

        uint8_t derived_acct[32];
        a3d_derive_account(pub_seed, pub_root, derived_acct);
        if (memcmp(derived_acct, batch->expected_accounts[i], 32) != 0) {
            free(keys); free(sig_digs); if (err_code) *err_code = 405; return 0;
        }
        u256_t rank = a3d_derive_tx_rank(batch->genesis, batch->expected_accounts[i], pub_seed, pub_root,
                                         leaf_idx, salt, batch->tx_msgs[i], batch->tx_lens[i]);
        if (!rank_codec_decode(codec, rank, residuals_out[i])) {
            free(keys); free(sig_digs); if (err_code) *err_code = 406; return 0;
        }
        memcpy(keys[i].acct, batch->expected_accounts[i], 32);
        keys[i].leaf_idx = leaf_idx;
        a3d_hash_signer_record(batch->expected_accounts[i], pm, batch->tx_msgs[i], batch->tx_lens[i], sig_digs + (size_t)i * 32u);
    }

    qsort(keys, batch->n_sigs, sizeof(a3b_acct_leaf_key_t), a3b_cmp_acct_leaf);
    for (uint32_t i = 1; i < batch->n_sigs; i++) {
        if (a3b_cmp_acct_leaf(&keys[i - 1], &keys[i]) == 0) {
            free(keys); free(sig_digs); if (err_code) *err_code = 407; return 0;
        }
    }
    free(keys);
    a3d_finalize_stmt_hash_b3(batch->genesis, batch->n_sigs, sig_digs, stmt_hash_out);
    free(sig_digs);
    return 1;
}

/* Scalar reference A3 Direct implicit-binding weight + public RHS compiler (0 Grøstl perms!) */
static void mithril_a3d_compile_weights(
    const mithril_a3b_public_batch_t *batch,
    const uint8_t (*residuals)[128],
    uint32_t n_hashes,
    bf256_t alpha_e,
    const bf256_t eq_c[64],
    const bf128_t map_x[256],
    bf128_t tau,
    const bf256_t *eq_lo,
    bf256_t *W_M0, bf256_t *W_M1, bf256_t *W_P0, bf256_t *W_P1, bf256_t *W_O,
    bf256_t *S_pub_auth_out
) {
    uint32_t out_len = eq_lo ? (n_hashes >> 7) : n_hashes;
    memset(W_M0, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_M1, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_P0, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_P1, 0, (size_t)out_len * sizeof(bf256_t));
    memset(W_O,  0, (size_t)out_len * sizeof(bf256_t));

    bf256_t S_pub = bf256_zero();
    bf256_t pow_a = alpha_e;

    for (uint32_t si = 0; si < batch->n_sigs; si++) {
        const uint8_t *pm = batch->pub_metas[si];
        uint32_t leaf_idx = a3b_get_be32(pm + 1);
        const uint8_t *pub_seed = pm + 5;
        const uint8_t *pub_root = pm + 29;
        uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;

        a3b_sig_topo_t topo;
        a3b_compile_sig_topology(leaf_idx, residuals[si], &topo);

        uint8_t ctx[MITHRIL_A3B_PERMS_PER_SIG][64];
        for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
            a3d_build_public_ctx64(topo.nodes[p].role, pub_seed, topo.nodes[p].leaf_idx,
                                   topo.nodes[p].node_idx, topo.nodes[p].step_or_height, ctx[p]);
        }

        /* 193 edge equations: internal copies have RHS == 0 (no mask!), root edge has RHS = <pub_root, eq_c[0..24]> */
        for (int ei = 0; ei < topo.n_edges; ei++) {
            const a3b_edge_t *ed = &topo.edges[ei];
            bf256_t w = pow_a;
            pow_a = bf256_mul(pow_a, alpha_e, tau);
            uint32_t hs = base_h + (uint32_t)ed->src_local;
            if (eq_lo) {
                uint32_t H = hs >> 7, l = hs & 127u;
                W_O[H] = bf256_add(W_O[H], bf256_mul(w, eq_lo[l], tau));
            } else {
                W_O[hs] = bf256_add(W_O[hs], w);
            }
            if (ed->dst_local == -1) {
                bf256_t rhs = bf256_zero();
                for (int c = 0; c < 25; c++)
                    rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[pub_root[c]]));
                S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
            } else {
                uint32_t hd = base_h + (uint32_t)ed->dst_local;
                if (eq_lo) {
                    uint32_t H = hd >> 7, l = hd & 127u;
                    bf256_t wl = bf256_mul(w, eq_lo[l], tau);
                    if (ed->dst_slot == 0) W_M0[H] = bf256_add(W_M0[H], wl);
                    else                   W_M1[H] = bf256_add(W_M1[H], wl);
                } else {
                    if (ed->dst_slot == 0) W_M0[hd] = bf256_add(W_M0[hd], w);
                    else                   W_M1[hd] = bf256_add(W_M1[hd], w);
                }
            }
        }

        /* 193 public address equations (direct bytes — ZERO mask permutations!) */
        for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
            bf256_t w = pow_a;
            pow_a = bf256_mul(pow_a, alpha_e, tau);
            uint32_t hp = base_h + (uint32_t)p;
            int is_chain = (topo.nodes[p].role == MITHRIL_A3B_ROLE_CHAIN);
            if (eq_lo) {
                uint32_t H = hp >> 7, l = hp & 127u;
                bf256_t wl = bf256_mul(w, eq_lo[l], tau);
                if (is_chain) W_P0[H] = bf256_add(W_P0[H], wl);
                W_P1[H] = bf256_add(W_P1[H], wl);
            } else {
                if (is_chain) W_P0[hp] = bf256_add(W_P0[hp], w);
                W_P1[hp] = bf256_add(W_P1[hp], w);
            }
            int c_start = is_chain ? 25 : 50;
            bf256_t rhs = bf256_zero();
            for (int c = c_start; c < 64; c++)
                rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[ctx[p][c]]));
            S_pub = bf256_add(S_pub, bf256_mul(w, rhs, tau));
        }
    }
    *S_pub_auth_out = S_pub;
}

#ifdef __cplusplus
static int mithril_a3d_validate_and_hash_batch_mt(
    const mithril_a3b_public_batch_t *batch,
    uint32_t n_hashes_capacity,
    const rank_codec_t *codec,
    uint8_t (*residuals_out)[128],
    uint8_t stmt_hash_out[32],
    int *err_code,
    int n_threads
) {
    if (n_threads <= 1 || !batch || batch->n_sigs < 32u)
        return mithril_a3d_validate_and_hash_batch(batch, n_hashes_capacity, codec, residuals_out, stmt_hash_out, err_code);
    if (batch->n_sigs == 0u || (uint64_t)batch->n_sigs * MITHRIL_A3B_PERMS_PER_SIG > (uint64_t)n_hashes_capacity) {
        if (err_code) *err_code = 401;
        return 0;
    }
    if ((uint32_t)n_threads > batch->n_sigs) n_threads = (int)batch->n_sigs;

    std::vector<a3b_acct_leaf_key_t> keys(batch->n_sigs);
    std::vector<uint8_t> sig_digs((size_t)batch->n_sigs * 32u);
    std::atomic<int> first_err(0);

    auto worker = [&](uint32_t s_beg, uint32_t s_end) {
        for (uint32_t i = s_beg; i < s_end; i++) {
            if (first_err.load(std::memory_order_relaxed) != 0) return;
            const uint8_t *pm = batch->pub_metas[i];
            if (pm[0] != MITHRIL_A3D_SELECTOR) { int z = 0; first_err.compare_exchange_strong(z, 403); return; }
            uint32_t leaf_idx = a3b_get_be32(pm + 1);
            if (leaf_idx >= (1u << MITHRIL_A3B_WALLET_H)) { int z = 0; first_err.compare_exchange_strong(z, 404); return; }
            const uint8_t *pub_seed = pm + 5;
            const uint8_t *pub_root = pm + 29;
            const uint8_t *salt     = pm + 54;

            uint8_t derived_acct[32];
            a3d_derive_account(pub_seed, pub_root, derived_acct);
            if (memcmp(derived_acct, batch->expected_accounts[i], 32) != 0) {
                int z = 0; first_err.compare_exchange_strong(z, 405); return;
            }
            u256_t rank = a3d_derive_tx_rank(batch->genesis, batch->expected_accounts[i], pub_seed, pub_root,
                                             leaf_idx, salt, batch->tx_msgs[i], batch->tx_lens[i]);
            if (!rank_codec_decode(codec, rank, residuals_out[i])) {
                int z = 0; first_err.compare_exchange_strong(z, 406); return;
            }
            memcpy(keys[i].acct, batch->expected_accounts[i], 32);
            keys[i].leaf_idx = leaf_idx;
            a3d_hash_signer_record(batch->expected_accounts[i], pm, batch->tx_msgs[i], batch->tx_lens[i],
                                   sig_digs.data() + (size_t)i * 32u);
        }
    };

    std::vector<std::thread> ths;
    ths.reserve(n_threads);
    for (int t = 0; t < n_threads; t++) {
        uint32_t s_beg = (batch->n_sigs * (uint32_t)t) / (uint32_t)n_threads;
        uint32_t s_end = (batch->n_sigs * (uint32_t)(t + 1)) / (uint32_t)n_threads;
        ths.emplace_back(worker, s_beg, s_end);
    }
    for (int t = 0; t < n_threads; t++) ths[t].join();

    int e = first_err.load();
    if (e != 0) { if (err_code) *err_code = e; return 0; }

    qsort(keys.data(), batch->n_sigs, sizeof(a3b_acct_leaf_key_t), a3b_cmp_acct_leaf);
    for (uint32_t i = 1; i < batch->n_sigs; i++) {
        if (a3b_cmp_acct_leaf(&keys[i - 1], &keys[i]) == 0) {
            if (err_code) *err_code = 407;
            return 0;
        }
    }

    a3d_finalize_stmt_hash_b3(batch->genesis, batch->n_sigs, sig_digs.data(), stmt_hash_out);
    return 1;
}

/* Factored Implicit-Binding A3 Direct Public Weight & RHS Compiler (100% bit-exact with scalar!):
 * Factors sig_a0[si] out of all 386 equations per signer (eliminating 524K bf256_mul!),
 * factors repeated pub_seed / leaf_idx bytes ONCE per signer, and uses 4 L1-resident byte LUTs! */
static void mithril_a3d_compile_weights_fast_mt(
    const mithril_a3b_public_batch_t *batch,
    const uint8_t (*residuals)[128],
    uint32_t n_hashes,
    bf256_t alpha_e,
    const bf256_t eq_c[64],
    const bf128_t map_x[256],
    bf128_t tau,
    const bf256_t eq_lo[128],
    bf256_t *W_M0, bf256_t *W_M1, bf256_t *W_P0, bf256_t *W_P1, bf256_t *W_O,
    bf256_t *S_pub_auth_out,
    int n_threads
) {
    uint32_t n_hh = n_hashes >> 7;
    memset(W_M0, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_M1, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_P0, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_P1, 0, (size_t)n_hh * sizeof(bf256_t));
    memset(W_O,  0, (size_t)n_hh * sizeof(bf256_t));

    if (n_threads < 1) n_threads = 1;
    if ((uint32_t)n_threads > batch->n_sigs) n_threads = (int)batch->n_sigs;
    if (batch->n_sigs < 16u) n_threads = 1;

    /* Precompute 4 tiny byte LUTs for bytes 60..63 (32 KiB, L1-resident!) */
    bf256_t lut_tail[4][256];
    for (int k = 0; k < 4; k++) {
        bf256_t ec = eq_c[60 + k];
        for (int v = 0; v < 256; v++) lut_tail[k][v] = bf256_mul_base(ec, map_x[v]);
    }
    bf256_t unary_hdr_const = bf256_add(
        bf256_mul_base(eq_c[25], map_x[MITHRIL_A3B_ROLE_CHAIN]),
        bf256_add(bf256_mul_base(eq_c[26], map_x[MITHRIL_A3D_PROFILE_ID]),
                  bf256_add(bf256_mul_base(eq_c[27], map_x[MITHRIL_A3D_HASH_MODE]),
                            lut_tail[3][0x02u])));

    /* Precompute apow[0..385] = alpha_e^0 .. alpha_e^385 ONCE (eliminates 524K pow_a muls!) */
    bf256_t apow[2u * MITHRIL_A3B_PERMS_PER_SIG];
    apow[0] = bf256_one();
    for (uint32_t k = 1u; k < 2u * MITHRIL_A3B_PERMS_PER_SIG; k++)
        apow[k] = bf256_mul(apow[k - 1u], alpha_e, tau);
    bf256_t step_sig = bf256_mul(apow[2u * MITHRIL_A3B_PERMS_PER_SIG - 1u], alpha_e, tau);

    std::vector<bf256_t> sig_a0(batch->n_sigs);
    bf256_t cur = alpha_e;
    for (uint32_t si = 0; si < batch->n_sigs; si++) {
        sig_a0[si] = cur;
        cur = bf256_mul(cur, step_sig, tau);
    }

    auto worker = [&](uint32_t s_beg, uint32_t s_end,
                      bf256_t *lM0, bf256_t *lM1, bf256_t *lP0, bf256_t *lP1, bf256_t *lO, bf256_t *lS) {
        bf256_t S_pub = bf256_zero();
        bf256_t acc_b0[128], acc_b1[256], acc_b2[256], acc_b3[256];
        memset(acc_b0, 0, sizeof(acc_b0));
        memset(acc_b1, 0, sizeof(acc_b1));
        memset(acc_b2, 0, sizeof(acc_b2));
        memset(acc_b3, 0, sizeof(acc_b3));

        for (uint32_t si = s_beg; si < s_end; si++) {
            const uint8_t *pm = batch->pub_metas[si];
            uint32_t leaf_idx = a3b_get_be32(pm + 1);
            const uint8_t *pub_seed = pm + 5;
            const uint8_t *pub_root = pm + 29;
            uint32_t base_h = si * MITHRIL_A3B_PERMS_PER_SIG;
            uint32_t H0 = base_h >> 7;
            bf256_t a0 = sig_a0[si];

            /* Factor repeated pub_seed + leaf_idx bytes ONCE per signer! */
            bf256_t base_unary = unary_hdr_const;
            for (int i = 0; i < 24; i++)
                base_unary = bf256_add(base_unary, bf256_mul_base(eq_c[29 + i], map_x[pub_seed[i]]));
            uint8_t lf_be[4]; a3b_put_be32(lf_be, leaf_idx);
            for (int i = 0; i < 4; i++)
                base_unary = bf256_add(base_unary, bf256_mul_base(eq_c[53 + i], map_x[lf_be[i]]));

            bf256_t base_bin = bf256_zero();
            for (int i = 0; i < 11; i++)
                base_bin = bf256_add(base_bin, bf256_mul_base(eq_c[50 + i], map_x[pub_seed[i]]));

            a3b_sig_topo_t topo;
            a3b_compile_sig_topology(leaf_idx, residuals[si], &topo);

            /* Accumulate local weights across at most 3 consecutive H buckets (H0, H0+1, H0+2) using apow[],
             * then scale by a0 = sig_a0[si] ONCE at the end of the signer! */
            bf256_t locM0[3] = { bf256_zero(), bf256_zero(), bf256_zero() };
            bf256_t locM1[3] = { bf256_zero(), bf256_zero(), bf256_zero() };
            bf256_t locP0[3] = { bf256_zero(), bf256_zero(), bf256_zero() };
            bf256_t locP1[3] = { bf256_zero(), bf256_zero(), bf256_zero() };
            bf256_t locO[3]  = { bf256_zero(), bf256_zero(), bf256_zero() };
            bf256_t S_loc    = bf256_zero();

            for (int ei = 0; ei < topo.n_edges; ei++) {
                const a3b_edge_t *ed = &topo.edges[ei];
                bf256_t w = apow[ei];
                uint32_t hs = base_h + (uint32_t)ed->src_local;
                uint32_t dHs = (hs >> 7) - H0;
                locO[dHs] = bf256_add(locO[dHs], bf256_mul(w, eq_lo[hs & 127u], tau));
                if (ed->dst_local == -1) {
                    bf256_t rhs = bf256_zero();
                    for (int c = 0; c < 25; c++)
                        rhs = bf256_add(rhs, bf256_mul_base(eq_c[c], map_x[pub_root[c]]));
                    S_loc = bf256_add(S_loc, bf256_mul(w, rhs, tau));
                } else {
                    uint32_t hd = base_h + (uint32_t)ed->dst_local;
                    uint32_t dHd = (hd >> 7) - H0;
                    bf256_t wl = bf256_mul(w, eq_lo[hd & 127u], tau);
                    if (ed->dst_slot == 0) locM0[dHd] = bf256_add(locM0[dHd], wl);
                    else                   locM1[dHd] = bf256_add(locM1[dHd], wl);
                }
            }
            bf256_t sum_w_unary = bf256_zero(), sum_w_bin = bf256_zero();
            for (int p = 0; p < (int)MITHRIL_A3B_PERMS_PER_SIG; p++) {
                bf256_t w_rel = apow[MITHRIL_A3B_PERMS_PER_SIG + (uint32_t)p];
                uint32_t hp = base_h + (uint32_t)p;
                uint32_t dHp = (hp >> 7) - H0;
                const a3b_node_meta_t *nd = &topo.nodes[p];
                bf256_t wl = bf256_mul(w_rel, eq_lo[hp & 127u], tau);
                bf256_t w_abs = bf256_mul(a0, w_rel, tau);
                if (nd->role == MITHRIL_A3B_ROLE_CHAIN) {
                    locP0[dHp] = bf256_add(locP0[dHp], wl);
                    locP1[dHp] = bf256_add(locP1[dHp], wl);
                    sum_w_unary = bf256_add(sum_w_unary, w_rel);
                    acc_b0[nd->node_idx & 127u]       = bf256_add(acc_b0[nd->node_idx & 127u],       w_abs);
                    acc_b2[nd->step_or_height & 255u] = bf256_add(acc_b2[nd->step_or_height & 255u], w_abs);
                } else {
                    locP1[dHp] = bf256_add(locP1[dHp], wl);
                    sum_w_bin = bf256_add(sum_w_bin, w_rel);
                    uint32_t ord  = a3d_binary_ordinal(nd->role, nd->leaf_idx, nd->node_idx, nd->step_or_height);
                    uint32_t tail = (ord << 2) | 1u;
                    acc_b1[(tail >> 16) & 255u] = bf256_add(acc_b1[(tail >> 16) & 255u], w_abs);
                    acc_b2[(tail >> 8)  & 255u] = bf256_add(acc_b2[(tail >> 8)  & 255u], w_abs);
                    acc_b3[tail         & 255u] = bf256_add(acc_b3[tail         & 255u], w_abs);
                }
            }
            S_loc = bf256_add(S_loc, bf256_mul(sum_w_unary, base_unary, tau));
            S_loc = bf256_add(S_loc, bf256_mul(sum_w_bin,   base_bin,   tau));
            S_pub = bf256_add(S_pub, bf256_mul(a0, S_loc, tau));
            for (uint32_t dH = 0u; dH < 3u && (H0 + dH) < n_hh; dH++) {
                uint32_t H = H0 + dH;
                lM0[H] = bf256_add(lM0[H], bf256_mul(a0, locM0[dH], tau));
                lM1[H] = bf256_add(lM1[H], bf256_mul(a0, locM1[dH], tau));
                lP0[H] = bf256_add(lP0[H], bf256_mul(a0, locP0[dH], tau));
                lP1[H] = bf256_add(lP1[H], bf256_mul(a0, locP1[dH], tau));
                lO[H]  = bf256_add(lO[H],  bf256_mul(a0, locO[dH],  tau));
            }
        }
        for (int v = 0; v < 128; v++) S_pub = bf256_add(S_pub, bf256_mul(acc_b0[v], lut_tail[0][v], tau));
        for (int v = 0; v < 256; v++) {
            S_pub = bf256_add(S_pub, bf256_mul(acc_b1[v], lut_tail[1][v], tau));
            S_pub = bf256_add(S_pub, bf256_mul(acc_b2[v], lut_tail[2][v], tau));
            S_pub = bf256_add(S_pub, bf256_mul(acc_b3[v], lut_tail[3][v], tau));
        }
        *lS = S_pub;
    };

    if (n_threads == 1) {
        worker(0u, batch->n_sigs, W_M0, W_M1, W_P0, W_P1, W_O, S_pub_auth_out);
        return;
    }

    std::vector<std::vector<bf256_t>> tW(n_threads, std::vector<bf256_t>((size_t)5u * n_hh, bf256_zero()));
    std::vector<bf256_t> tS(n_threads, bf256_zero());
    std::vector<std::thread> ths;
    ths.reserve(n_threads);
    for (int t = 0; t < n_threads; t++) {
        uint32_t s_beg = (batch->n_sigs * (uint32_t)t) / (uint32_t)n_threads;
        uint32_t s_end = (batch->n_sigs * (uint32_t)(t + 1)) / (uint32_t)n_threads;
        bf256_t *base = tW[t].data();
        ths.emplace_back(worker, s_beg, s_end,
                         base + 0u * n_hh, base + 1u * n_hh, base + 2u * n_hh, base + 3u * n_hh, base + 4u * n_hh, &tS[t]);
    }
    bf256_t S_tot = bf256_zero();
    for (int t = 0; t < n_threads; t++) {
        ths[t].join();
        S_tot = bf256_add(S_tot, tS[t]);
        const bf256_t *base = tW[t].data();
        for (uint32_t H = 0; H < n_hh; H++) {
            W_M0[H] = bf256_add(W_M0[H], base[0u * n_hh + H]);
            W_M1[H] = bf256_add(W_M1[H], base[1u * n_hh + H]);
            W_P0[H] = bf256_add(W_P0[H], base[2u * n_hh + H]);
            W_P1[H] = bf256_add(W_P1[H], base[3u * n_hh + H]);
            W_O[H]  = bf256_add(W_O[H],  base[4u * n_hh + H]);
        }
    }
    *S_pub_auth_out = S_tot;
}
#endif

#endif /* MITHRIL_A3B_BINDING_H */
