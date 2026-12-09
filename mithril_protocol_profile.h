#ifndef MITHRIL_PROTOCOL_PROFILE_H
#define MITHRIL_PROTOCOL_PROFILE_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Mithril Canonical Verifier-Controlled Protocol & Security Profile
 *
 * Security invariant:
 *   The verifier — NEVER the prover's wire header — dictates the required
 *   protocol version, field widths, commitment geometry, hash construction,
 *   FRI folding schedule, minimum query count, minimum PoW grinding bits,
 *   statement type (workload mode), ring-switch mode, and public statement
 *   digest. Any mismatch or downgrade is rejected BEFORE decoding the proof
 *   body, and the entire canonical profile + public statement digest is bound
 *   into the Fiat-Shamir transcript.
 *
 * Hashing Convention Distinction (MUST NOT BE CONFLATED):
 *   1. Leaf hashing (MITHRIL_HASH_BLAKE3_STD):
 *        Standard BLAKE3 (RFC / official crate) with 1,024-byte chunks,
 *        incrementing chunk_counter, B3_CHUNK_START/B3_CHUNK_END, and
 *        internal BLAKE3 parent CV reduction with B3_PARENT | B3_ROOT.
 *        - RS32 narrow-leaf leaves are ALWAYS 768 B (< 1,024 B => 1 chunk).
 *        - Legacy wide-leaf leaves (1,536 B / 6,144 B / 24,576 B) use full
 *          standard multi-chunk BLAKE3.
 *   2. Outer Mithril Merkle-tree parent compression:
 *        Domain-separated single-block BLAKE3 parent compression:
 *          compress(IV, left32 || right32, counter=0, block_len=64, flags=B3_PARENT)
 *        (explicitly WITHOUT B3_ROOT, distinct from BLAKE3's internal chunk tree).
 * ============================================================================ */

#define MITHRIL_WIRE_RS32_V1            1u  /* RS32 narrow-leaf (768 B, standard BLAKE3 at all scales) */
#define MITHRIL_WIRE_WIDE_V2            2u  /* Post-audit wide-leaf (standard multi-chunk BLAKE3 + canonical header) */

#define MITHRIL_HASH_BLAKE3_STD         1u  /* Standard BLAKE3 leaves + B3_PARENT outer Merkle */
#define MITHRIL_HASH_GROSTL_P512        2u  /* Grøstl-P512 MMO Merkle (optional QROM mode) */

#define MITHRIL_ERR_PROFILE_INVALID     112
#define MITHRIL_ERR_VERSION_MISMATCH    113
#define MITHRIL_ERR_GEOMETRY_MISMATCH   114
#define MITHRIL_ERR_CRYPTO_MISMATCH     115
#define MITHRIL_ERR_SECURITY_DOWNGRADE  116
#define MITHRIL_ERR_STMT_RS_MISMATCH    117

/* Canonical wire header carried at the start of post-audit serialized proofs */
typedef struct {
    uint32_t wire_version;
    uint32_t field_bits;        /* 256 (GF(2^256) diag) or 512 (provisional PQ) */
    uint32_t base_field_bits;   /* 128 (GF(2^128)) */
    uint32_t commit_field_bits; /* 32 (RS32 narrow-leaf) or 16 (legacy wide-leaf) */
    uint32_t hash_id;           /* MITHRIL_HASH_BLAKE3_STD or MITHRIL_HASH_GROSTL_P512 */
    uint32_t digest_bytes;      /* 32 (diag) or 48/64 (provisional PQ) */
    uint32_t n_hashes;
    uint32_t log_interleave;
    uint32_t log_k;
    uint32_t log_rs;
    uint32_t leaf_bytes;        /* 768 (RS32) or 256*P1_N_CHUNKS (wide-leaf) */
    uint32_t n_fri_trees;
    uint32_t fri_arities[4];
    uint32_t k_final;
    uint32_t n_queries;
    uint32_t pow_bits;
    uint32_t wl_mode;           /* 0=Indep, 1=Fixed16, 2=VarLen, 3=BinaryMerkle */
    uint32_t rs_mode;           /* 0=Legacy, 3=Radix448, 4=7-Round */
    uint8_t  public_stmt_hash[32]; /* 32B digest binding public inputs / statement mask */
} mithril_canonical_hdr_t;

/* Verifier-controlled expected policy (caller constructs and passes to verifier) */
typedef struct {
    uint32_t expected_wire_version;
    uint32_t expected_field_bits;
    uint32_t expected_base_field_bits;
    uint32_t expected_commit_field_bits;
    uint32_t expected_hash_id;
    uint32_t expected_digest_bytes;
    uint32_t expected_n_hashes;
    uint32_t expected_log_interleave;
    uint32_t expected_log_k;
    uint32_t expected_log_rs;
    uint32_t expected_leaf_bytes;
    uint32_t expected_n_fri_trees;
    uint32_t expected_fri_arities[4];
    uint32_t expected_k_final;
    uint32_t min_n_queries;
    uint32_t max_n_queries;     /* e.g. MAX_QUERIES = 256 (or 512 for provisional PQ) */
    uint32_t min_pow_bits;
    uint32_t expected_wl_mode;
    uint32_t expected_rs_mode;
    uint8_t  expected_public_stmt_hash[32];
} mithril_protocol_profile_t;

/* Validate a canonical wire header against the verifier's expected policy BEFORE
 * decoding any proof body bytes. Returns 1 on full match, 0 on rejection with *err_out. */
static inline int mithril_profile_validate_hdr(
    const mithril_canonical_hdr_t *hdr,
    const mithril_protocol_profile_t *prof,
    int *err_out
) {
    if (!hdr || !prof || prof->min_n_queries == 0u ||
        prof->min_n_queries > prof->max_n_queries || prof->min_pow_bits > 64u) {
        if (err_out) *err_out = MITHRIL_ERR_PROFILE_INVALID;
        return 0;
    }
    if (hdr->wire_version != prof->expected_wire_version) {
        if (err_out) *err_out = MITHRIL_ERR_VERSION_MISMATCH;
        return 0;
    }
    if (hdr->field_bits != prof->expected_field_bits ||
        hdr->base_field_bits != prof->expected_base_field_bits ||
        hdr->commit_field_bits != prof->expected_commit_field_bits ||
        hdr->hash_id != prof->expected_hash_id ||
        hdr->digest_bytes != prof->expected_digest_bytes) {
        if (err_out) *err_out = MITHRIL_ERR_CRYPTO_MISMATCH;
        return 0;
    }
    if (hdr->n_hashes != prof->expected_n_hashes ||
        hdr->log_interleave != prof->expected_log_interleave ||
        hdr->log_k != prof->expected_log_k ||
        hdr->log_rs != prof->expected_log_rs ||
        hdr->leaf_bytes != prof->expected_leaf_bytes ||
        hdr->n_fri_trees != prof->expected_n_fri_trees ||
        hdr->k_final != prof->expected_k_final) {
        if (err_out) *err_out = MITHRIL_ERR_GEOMETRY_MISMATCH;
        return 0;
    }
    for (uint32_t i = 0; i < 4u; i++) {
        if (hdr->fri_arities[i] != prof->expected_fri_arities[i]) {
            if (err_out) *err_out = MITHRIL_ERR_GEOMETRY_MISMATCH;
            return 0;
        }
    }
    /* Reject malformed enum / range values */
    if (hdr->n_queries == 0u || hdr->n_queries > prof->max_n_queries ||
        hdr->pow_bits > 64u || hdr->wl_mode > 5u ||
        (hdr->rs_mode != 0u && hdr->rs_mode != 3u && hdr->rs_mode != 4u)) {
        if (err_out) *err_out = 102;
        return 0;
    }
    /* Reject prover-chosen security downgrade (fewer queries or less PoW work!) */
    if (hdr->n_queries < prof->min_n_queries || hdr->pow_bits < prof->min_pow_bits) {
        if (err_out) *err_out = MITHRIL_ERR_SECURITY_DOWNGRADE;
        return 0;
    }
    /* Reject statement-type, ring-switch mode, or public-statement mismatch */
    if (hdr->wl_mode != prof->expected_wl_mode ||
        hdr->rs_mode != prof->expected_rs_mode ||
        memcmp(hdr->public_stmt_hash, prof->expected_public_stmt_hash, 32) != 0) {
        if (err_out) *err_out = MITHRIL_ERR_STMT_RS_MISMATCH;
        return 0;
    }
    return 1;
}

/* Explicit little-endian, padding-independent canonical header serialization.
 * Wire layout: 21 x uint32_t LE (84 B) + public_stmt_hash[32] (32 B) = 116 B.
 * Always use these helpers when absorbing into Fiat-Shamir or writing to wire
 * so transcript binding never depends on host endianness or C struct layout. */
#define MITHRIL_CANONICAL_HDR_WIRE_BYTES 116u

static inline void mithril_put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline uint32_t mithril_get_u32_le(const uint8_t *src) {
    return (uint32_t)src[0] | ((uint32_t)src[1] << 8) |
           ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 24);
}

static inline void mithril_canonical_hdr_encode_le(
    const mithril_canonical_hdr_t *hdr,
    uint8_t out[MITHRIL_CANONICAL_HDR_WIRE_BYTES]
) {
    const uint32_t words[21] = {
        hdr->wire_version, hdr->field_bits, hdr->base_field_bits, hdr->commit_field_bits,
        hdr->hash_id, hdr->digest_bytes, hdr->n_hashes, hdr->log_interleave,
        hdr->log_k, hdr->log_rs, hdr->leaf_bytes, hdr->n_fri_trees,
        hdr->fri_arities[0], hdr->fri_arities[1], hdr->fri_arities[2], hdr->fri_arities[3],
        hdr->k_final, hdr->n_queries, hdr->pow_bits, hdr->wl_mode, hdr->rs_mode
    };
    for (uint32_t i = 0; i < 21u; i++) mithril_put_u32_le(out + i * 4u, words[i]);
    memcpy(out + 84u, hdr->public_stmt_hash, 32u);
}

static inline void mithril_canonical_hdr_decode_le(
    const uint8_t in[MITHRIL_CANONICAL_HDR_WIRE_BYTES],
    mithril_canonical_hdr_t *hdr
) {
    hdr->wire_version      = mithril_get_u32_le(in +  0u);
    hdr->field_bits        = mithril_get_u32_le(in +  4u);
    hdr->base_field_bits   = mithril_get_u32_le(in +  8u);
    hdr->commit_field_bits = mithril_get_u32_le(in + 12u);
    hdr->hash_id           = mithril_get_u32_le(in + 16u);
    hdr->digest_bytes      = mithril_get_u32_le(in + 20u);
    hdr->n_hashes          = mithril_get_u32_le(in + 24u);
    hdr->log_interleave    = mithril_get_u32_le(in + 28u);
    hdr->log_k             = mithril_get_u32_le(in + 32u);
    hdr->log_rs            = mithril_get_u32_le(in + 36u);
    hdr->leaf_bytes        = mithril_get_u32_le(in + 40u);
    hdr->n_fri_trees       = mithril_get_u32_le(in + 44u);
    hdr->fri_arities[0]    = mithril_get_u32_le(in + 48u);
    hdr->fri_arities[1]    = mithril_get_u32_le(in + 52u);
    hdr->fri_arities[2]    = mithril_get_u32_le(in + 56u);
    hdr->fri_arities[3]    = mithril_get_u32_le(in + 60u);
    hdr->k_final           = mithril_get_u32_le(in + 64u);
    hdr->n_queries         = mithril_get_u32_le(in + 68u);
    hdr->pow_bits          = mithril_get_u32_le(in + 72u);
    hdr->wl_mode           = mithril_get_u32_le(in + 76u);
    hdr->rs_mode           = mithril_get_u32_le(in + 80u);
    memcpy(hdr->public_stmt_hash, in + 84u, 32u);
}

#ifdef __cplusplus
}
#endif

#endif /* MITHRIL_PROTOCOL_PROFILE_H */
