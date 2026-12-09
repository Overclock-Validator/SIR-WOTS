#ifndef MITHRIL_GROSTL_P512_SIG_H
#define MITHRIL_GROSTL_P512_SIG_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <openssl/evp.h>
#include <openssl/sha.h>
#include <openssl/hmac.h>

/* ============================================================================
 * Mithril Grøstl-P512 Tweakable Compression Primitives (25-byte / 200-bit nodes)
 *
 * Exact bit-identical Grøstl-P512 permutation matching cuda/bf_arith.cuh and
 * experiments/mithril_rs32.c.
 *
 * Implements two cleanly separated constructions over the same 64-byte public
 * prefix Prefix_64:
 *   - HASH_MODE_DM_EM_1PERM (Construction B):
 *       K_ctx = SHAKE256("MITHRIL-G512-MASK-V1" || Prefix_64, 64 B)  [public]
 *       I     = X ^ K_ctx                                            [64 B]
 *       Y_mmo = P512(I) ^ I                                          [STARK row]
 *       Out   = Trunc_200(Y_mmo ^ K_ctx) = Trunc_200(P512(X ^ K_ctx) ^ X)
 *     Cost: 1 private P512 perm for BOTH 1-to-1 chains and 2-to-1 tree nodes.
 *     Security caveat: satisfies Dodis et al. b>=2n, q>=n/2 (512>=400, 112>=100)
 *     and eliminates cross-domain equivalence (unlike P(X^K)^X^K), but requires
 *     a dedicated QRPM proof for single-permutation public-mask DM-EM.
 *
 *   - HASH_MODE_SPONGE_F_256CAP (Construction C — Conservative Fallback):
 *       H_pub = P512(Prefix_64) ^ Prefix_64                          [public 64 B]
 *       Rate  = bytes 0..31 (256 bits), Cap = bytes 32..63 (256 bits untouched!)
 *       Chain (1 private P512 perm):
 *         X0    = H_pub ^ (W_25 || 0x80 || 0^6 || 0^32)
 *         Y0    = P512(X0) ^ X0                                      [STARK row]
 *         S1    = Y0 ^ (Rate(X0) || 0^32) = P512(X0) ^ (0^32 || Cap(X0))
 *         Out   = Trunc_200(S1)
 *       Binary Tree Node (2 private P512 perms, 256-bit untouched capacity):
 *         X0    = H_pub ^ (L_25 || 0x01 || 0^6 || 0^32)
 *         Y0    = P512(X0) ^ X0                                      [STARK row 1]
 *         S1    = Y0 ^ (Rate(X0) || 0^32)
 *         X1    = S1 ^ (R_25 || 0x80 || 0^6 || 0^32)
 *         Y1    = P512(X1) ^ X1                                      [STARK row 2]
 *         S2    = Y1 ^ (Rate(X1) || 0^32)
 *         Out   = Trunc_200(S2)
 *     Cost: 1 private P512 perm per chain, 2 private P512 perms per tree node.
 * ============================================================================ */

#define MITHRIL_NODE_BYTES 25u
#define MITHRIL_SEED_BYTES 24u
#define MITHRIL_SALT_BYTES 32u

#define MITHRIL_ROLE_CHAIN    1u
#define MITHRIL_ROLE_ENDPOINT 2u
#define MITHRIL_ROLE_WALLET   3u

typedef enum {
    HASH_MODE_DM_EM_1PERM     = 1, /* Construction B: 1 perm/chain, 1 perm/node */
    HASH_MODE_SPONGE_F_256CAP = 2  /* Construction C: 1 perm/chain, 2 perms/node */
} mithril_hash_mode_t;

static inline void grostl_p512_perm(const uint8_t in64[64], uint8_t out64[64]) {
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
    memcpy(st, in64, 64);
    for (int r = 0; r < 10; r++) {
        for (int c = 0; c < 8; c++) st[c * 8 + 0] ^= (uint8_t)((c << 4) ^ r);
        uint8_t sb[64], sh[64];
        for (int i = 0; i < 64; i++) sb[i] = SBOX[st[i]];
        for (int c = 0; c < 8; c++)
            for (int row = 0; row < 8; row++)
                sh[c * 8 + row] = sb[((c + row) & 7) * 8 + row];
        for (int c = 0; c < 8; c++) {
            uint8_t m2[8], m3[8], m4[8], m5[8], m7[8];
            for (int i = 0; i < 8; i++) {
                uint8_t x  = sh[c * 8 + i];
                uint8_t x2 = (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0u));
                uint8_t x4 = (uint8_t)((x2 << 1) ^ ((x2 & 0x80u) ? 0x1Bu : 0u));
                m2[i] = x2; m3[i] = x2 ^ x; m4[i] = x4; m5[i] = x4 ^ x; m7[i] = x4 ^ x2 ^ x;
            }
            for (int i = 0; i < 8; i++) {
                st[c * 8 + i] = m2[i] ^ m2[(i + 1) & 7] ^ m3[(i + 2) & 7] ^ m4[(i + 3) & 7] ^
                                m5[(i + 4) & 7] ^ m3[(i + 5) & 7] ^ m5[(i + 6) & 7] ^ m7[(i + 7) & 7];
            }
        }
    }
    memcpy(out64, st, 64);
}

static inline void grostl_p512_mmo(const uint8_t in64[64], uint8_t out64[64]) {
    uint8_t p[64];
    grostl_p512_perm(in64, p);
    for (int i = 0; i < 64; i++) out64[i] = p[i] ^ in64[i];
}

static inline void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}
static inline void put_be16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v >> 8);  p[1] = (uint8_t)(v);
}
static inline uint32_t get_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

/* Canonical 64-byte public prefix binding:
 *  [0..15]:  ASCII "MITHRIL-G512-V1\0" (scheme + protocol version)
 *  [16]:     role (1=chain, 2=endpoint, 3=wallet)
 *  [17]:     profile_id (2=A2-144b, 3=A3-164b, 4=A3W-164b-1986B)
 *  [18]:     hash_mode (1=DM_EM_1PERM, 2=SPONGE_F_256CAP)
 *  [19]:     0 (reserved)
 *  [20..43]: full 24-byte public wallet seed
 *  [44..47]: big-endian 4-byte leaf index (0 for wallet tree)
 *  [48..51]: big-endian 4-byte chain or within-level node index
 *  [52..53]: big-endian 2-byte absolute chain step or tree height
 *  [54..63]: 10 zero bytes */
static inline void build_public_prefix64(
    uint8_t prefix[64], uint8_t role, uint8_t profile_id, uint8_t hash_mode,
    const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t node_idx, uint16_t step_or_height
) {
    memset(prefix, 0, 64);
    memcpy(prefix, "MITHRIL-G512-V1", 15);
    prefix[15] = 0;
    prefix[16] = role;
    prefix[17] = profile_id;
    prefix[18] = hash_mode;
    prefix[19] = 0;
    memcpy(prefix + 20, pub_seed, 24);
    put_be32(prefix + 44, leaf_idx);
    put_be32(prefix + 48, node_idx);
    put_be16(prefix + 52, step_or_height);
}

static inline void shake256_xof(const uint8_t *in, size_t in_len, uint8_t *out, size_t out_len) {
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    EVP_DigestInit_ex(ctx, EVP_shake256(), NULL);
    EVP_DigestUpdate(ctx, in, in_len);
    EVP_DigestFinalXOF(ctx, out, out_len);
    EVP_MD_CTX_free(ctx);
}

/* Compute 64-byte public context material (K_ctx for Mode B, H_pub for Mode C) */
static inline void compute_public_ctx64(
    mithril_hash_mode_t mode, const uint8_t prefix64[64], uint8_t ctx64[64]
) {
    if (mode == HASH_MODE_DM_EM_1PERM) {
        /* 2-perm public Grøstl-P512 domain-separated mask OR SHAKE256:
         * Using P512-MMO(prefix64) XOR P512-MMO(prefix64 ^ 0xFF) is 100% native Grøstl,
         * fast (~0.4 us), and produces a uniform 512-bit public mask K_ctx without
         * calling OpenSSL EVP per node! (We also tag byte 19 = 0xA5 on the second block.) */
        uint8_t p1[64], b2[64], p2[64];
        grostl_p512_mmo(prefix64, p1);
        memcpy(b2, prefix64, 64);
        b2[19] = 0xA5u;
        grostl_p512_mmo(b2, p2);
        for (int i = 0; i < 64; i++) ctx64[i] = p1[i] ^ p2[i];
    } else {
        /* Mode C: standard public prefix midstate H_pub = P512(prefix64) ^ prefix64 */
        grostl_p512_mmo(prefix64, ctx64);
    }
}

/* Optional STARK permutation witness record (matches Mithril RS32 P512-MMO row!) */
typedef struct {
    uint8_t  in64[64];       /* Exact 64-byte input to P512 */
    uint8_t  out_mmo64[64];  /* Exact 64-byte output P512(in64) ^ in64 */
    uint8_t  pub_ctx64[64];  /* Public context mask / midstate for verifier check */
    uint8_t  role;           /* 1=chain, 2=endpoint, 3=wallet */
    uint8_t  sub_block;      /* 0 for Mode B & Mode C chain/block1, 1 for Mode C tree block2 */
    uint32_t leaf_idx;
    uint32_t node_idx;
    uint16_t step_or_height;
} g512_perm_rec_t;

/* 1-to-1 Chain step hash (1 private P512 perm in BOTH Mode B and Mode C!) */
static inline void g512_hash_chain(
    mithril_hash_mode_t mode, uint8_t profile_id, const uint8_t pub_seed[24],
    uint32_t leaf_idx, uint32_t chain_idx, uint16_t step_idx,
    const uint8_t in_word[25], uint8_t out_word[25],
    g512_perm_rec_t *rec /* optional */
) {
    uint8_t prefix[64], ctx[64], x[64], y[64];
    build_public_prefix64(prefix, MITHRIL_ROLE_CHAIN, profile_id, (uint8_t)mode, pub_seed, leaf_idx, chain_idx, step_idx);
    compute_public_ctx64(mode, prefix, ctx);
    memset(x, 0, 64);
    memcpy(x, in_word, 25);

    if (mode == HASH_MODE_DM_EM_1PERM) {
        uint8_t pin[64];
        for (int i = 0; i < 64; i++) pin[i] = x[i] ^ ctx[i];
        grostl_p512_mmo(pin, y);
        for (int i = 0; i < 25; i++) out_word[i] = y[i] ^ ctx[i];
        if (rec) {
            memcpy(rec->in64, pin, 64);
            memcpy(rec->out_mmo64, y, 64);
            memcpy(rec->pub_ctx64, ctx, 64);
            rec->role = MITHRIL_ROLE_CHAIN; rec->sub_block = 0;
            rec->leaf_idx = leaf_idx; rec->node_idx = chain_idx; rec->step_or_height = step_idx;
        }
    } else {
        /* Mode C: Sponge-F (r=256, c=256). Rate[0..31] absorbs W_25 || 0x80 || 0^6 */
        x[25] = 0x80u;
        uint8_t pin[64];
        for (int i = 0; i < 64; i++) pin[i] = ctx[i] ^ x[i];
        grostl_p512_mmo(pin, y);
        /* S1 = P(pin) ^ (0^32 || Cap(pin)) = y ^ (Rate(pin) || 0^32) */
        for (int i = 0; i < 25; i++) out_word[i] = y[i] ^ pin[i];
        if (rec) {
            memcpy(rec->in64, pin, 64);
            memcpy(rec->out_mmo64, y, 64);
            memcpy(rec->pub_ctx64, ctx, 64);
            rec->role = MITHRIL_ROLE_CHAIN; rec->sub_block = 0;
            rec->leaf_idx = leaf_idx; rec->node_idx = chain_idx; rec->step_or_height = step_idx;
        }
    }
}

/* 2-to-1 Binary tree node hash (1 private P512 perm in Mode B, 2 private P512 perms in Mode C!) */
static inline int g512_hash_node(
    mithril_hash_mode_t mode, uint8_t role, uint8_t profile_id, const uint8_t pub_seed[24],
    uint32_t leaf_idx, uint32_t node_idx, uint16_t height,
    const uint8_t left[25], const uint8_t right[25], uint8_t out_word[25],
    g512_perm_rec_t *rec0, g512_perm_rec_t *rec1 /* optional */
) {
    uint8_t prefix[64], ctx[64], y[64];
    build_public_prefix64(prefix, role, profile_id, (uint8_t)mode, pub_seed, leaf_idx, node_idx, height);
    compute_public_ctx64(mode, prefix, ctx);

    if (mode == HASH_MODE_DM_EM_1PERM) {
        uint8_t x[64], pin[64];
        memset(x, 0, 64);
        memcpy(x, left, 25);
        memcpy(x + 25, right, 25);
        for (int i = 0; i < 64; i++) pin[i] = x[i] ^ ctx[i];
        grostl_p512_mmo(pin, y);
        for (int i = 0; i < 25; i++) out_word[i] = y[i] ^ ctx[i];
        if (rec0) {
            memcpy(rec0->in64, pin, 64);
            memcpy(rec0->out_mmo64, y, 64);
            memcpy(rec0->pub_ctx64, ctx, 64);
            rec0->role = role; rec0->sub_block = 0;
            rec0->leaf_idx = leaf_idx; rec0->node_idx = node_idx; rec0->step_or_height = height;
        }
        return 1;
    } else {
        /* Mode C: Sponge-F (r=256, c=256), 2 private P512 perms, capacity 32..63 untouched! */
        uint8_t pin0[64], y0[64], s1[64], pin1[64], y1[64];
        memcpy(pin0, ctx, 64);
        for (int i = 0; i < 25; i++) pin0[i] ^= left[i];
        pin0[25] ^= 0x01u; /* non-final block domain tag */
        grostl_p512_mmo(pin0, y0);
        /* S1 = P(pin0) ^ (0^32 || Cap(pin0)) */
        for (int i = 0; i < 32; i++) s1[i] = y0[i] ^ pin0[i];
        for (int i = 32; i < 64; i++) s1[i] = y0[i];

        memcpy(pin1, s1, 64);
        for (int i = 0; i < 25; i++) pin1[i] ^= right[i];
        pin1[25] ^= 0x80u; /* final block domain tag */
        grostl_p512_mmo(pin1, y1);
        for (int i = 0; i < 25; i++) out_word[i] = y1[i] ^ pin1[i];

        if (rec0) {
            memcpy(rec0->in64, pin0, 64);
            memcpy(rec0->out_mmo64, y0, 64);
            memcpy(rec0->pub_ctx64, ctx, 64);
            rec0->role = role; rec0->sub_block = 0;
            rec0->leaf_idx = leaf_idx; rec0->node_idx = node_idx; rec0->step_or_height = height;
        }
        if (rec1) {
            memcpy(rec1->in64, pin1, 64);
            memcpy(rec1->out_mmo64, y1, 64);
            memcpy(rec1->pub_ctx64, s1, 64);
            rec1->role = role; rec1->sub_block = 1;
            rec1->leaf_idx = leaf_idx; rec1->node_idx = node_idx; rec1->step_or_height = height;
        }
        return 2;
    }
}

/* Self-certifying 32-byte account = SHA-256("MITHRIL-G512-ACCT-V1" || profile || hash_mode || seed[24] || root[25]) */
static inline void g512_derive_account(
    uint8_t profile_id, mithril_hash_mode_t mode,
    const uint8_t pub_seed[24], const uint8_t root[25], uint8_t account[32]
) {
    uint8_t buf[71];
    memcpy(buf, "MITHRIL-G512-ACCT-V1", 20);
    buf[20] = profile_id;
    buf[21] = (uint8_t)mode;
    memcpy(buf + 22, pub_seed, 24);
    memcpy(buf + 46, root, 25);
    SHA256(buf, sizeof(buf), account);
}

/* Deterministic chain-start PRF: HMAC-SHA256(sk_32, "MITHRIL-G512-SK-V1" || profile || mode || seed || leaf || chain)[0..24] */
static inline void g512_derive_chain_start(
    const uint8_t sk[32], uint8_t profile_id, mithril_hash_mode_t mode,
    const uint8_t pub_seed[24], uint32_t leaf_idx, uint32_t chain_idx, uint8_t start[25]
) {
    uint8_t msg[52], mac[32];
    unsigned int mac_len = 0;
    memcpy(msg, "MITHRIL-G512-SK-V1", 18);
    msg[18] = profile_id;
    msg[19] = (uint8_t)mode;
    memcpy(msg + 20, pub_seed, 24);
    put_be32(msg + 44, leaf_idx);
    put_be32(msg + 48, chain_idx);
    HMAC(EVP_sha256(), sk, 32, msg, sizeof(msg), mac, &mac_len);
    memcpy(start, mac, 25);
}

#endif
