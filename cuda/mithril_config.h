#ifndef MITHRIL_CUDA_CONFIG_H
#define MITHRIL_CUDA_CONFIG_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Mithril Parameterized GPU/CPU Prover Configuration (Milestone 1 — sm_90+)
 *
 * All security-bearing parameters (field width, digest width, commitment
 * geometry, FRI query count, PoW grinding, ring-switch mode, witness mode)
 * are explicitly parameterized — NEVER hardcoded to the diagnostic profile.
 *
 * IMPORTANT (Provisional PQ Security Policy):
 *   - MITHRIL_PROFILE_DIAG_156Q (32B field, 32B digest, 156q, pow=0/20) is a
 *     diagnostic/performance control profile only.
 *   - Proposed 128-bit PQ profiles (e.g., 48B/64B digests, 64B GF(2^512),
 *     272q+pow20 or 416q+pow0) are EXPLICITLY PROVISIONAL until independent
 *     QROM soundness analysis establishes their validity.
 * ============================================================================ */

typedef enum {
    MITHRIL_PROFILE_DIAG_156Q        = 0, /* 32B GF(2^256), 32B BLAKE3, 156q, pow=0/20 (diagnostic control) */
    MITHRIL_PROFILE_PQ_PROVISIONAL_A = 1, /* PROVISIONAL: 64B GF(2^512), 48B digest, 272q, pow=20 (UNPROVEN QROM!) */
    MITHRIL_PROFILE_PQ_PROVISIONAL_B = 2  /* PROVISIONAL: 64B GF(2^512), 64B digest, 416q, pow=0  (UNPROVEN QROM!) */
} mithril_sec_profile_t;

typedef enum {
    MITHRIL_WIT_DENSE_XY = 0, /* Store dense X,Y trace in HBM; single-pass fused R0-R2 contractions */
    MITHRIL_WIT_REGEN_XY = 1  /* Regenerate X/Y per-challenge on-the-fly from committed inputs/Y */
} mithril_witness_mode_t;

typedef enum {
    MITHRIL_RS_RADIX448 = 3, /* 3 FS rounds, 416 B ring-switch payload */
    MITHRIL_RS_7ROUND   = 4  /* 7 FS rounds, 224 B ring-switch payload */
} mithril_rs_mode_t;

typedef enum {
    MITHRIL_O2_AUTO_SM90_BMMA = 0, /* Hopper sm_90 native b1 AND+POPC MMA (falls back on non-sm_90) */
    MITHRIL_O2_LOP3_BITPLANE  = 1, /* Portable LOP3 bit-plane matrix multiply */
    MITHRIL_O2_INT8_TABLE     = 2  /* Portable byte-table / INT8 alternative */
} mithril_o2_backend_t;

typedef struct {
    /* Core geometry */
    uint32_t log_n_hashes;      /* 13 (8K), 14 (16K), 16 (64K), 18 (262K), 20 (1M) */
    uint32_t n_hashes;          /* 1u << log_n_hashes */
    uint32_t log_k;             /* log_n_hashes + 1 (message domain = 2*N words of 8 E-lanes) */
    uint32_t log_rs;            /* log_k + rate_log (rate 1/4 => log_n_hashes + 3) */
    uint32_t rate_log;          /* default 2 (rate 1/4) */
    uint32_t leaf_lanes;        /* constant 8 lanes => 768 B native leaf0 */
    uint32_t n_polys;           /* 3 committed polynomials (M, Z, O) */

    /* Parameterized security knobs */
    mithril_sec_profile_t profile;
    uint32_t field_bytes;       /* 32 (GF(2^256)) or 64 (GF(2^512) provisional) */
    uint32_t digest_bytes;      /* 32 (diagnostic) or 48/64 (provisional) */
    uint32_t n_queries;         /* e.g. 156 (diag), 272/416 (provisional) */
    uint32_t pow_bits;          /* 0 or 20 */
    uint32_t rs_mode;           /* MITHRIL_RS_RADIX448 or MITHRIL_RS_7ROUND */
    uint32_t wl_mode;           /* 0=Indep, 1=Fixed16, 2=VarLen, 3=BinaryMerkle */

    /* FRI folding schedule (8-way grouped trees matching mithril_rs32.c) */
    uint32_t n_fri_trees;
    uint32_t fri_arities[4];    /* e.g. {8,8}, {8,4}, {8,8,2}, {8,8,8}, {8,8,8,2} */
    uint32_t r_stop;
    uint32_t k_final;           /* final polynomial coefficients (128 at 8K, 512 at >=16K) */

    /* GPU execution strategy knobs (retained as explicit experimental comparators) */
    mithril_witness_mode_t witness_mode;
    mithril_o2_backend_t   o2_backend;
    uint32_t               use_uniform_gf32; /* 1=Uniform GF(2^32) (warp-uniform), 0=Mixed GF16/32 */
    const char            *profile_label;
} mithril_cfg_t;

static inline int mithril_cfg_init(
    mithril_cfg_t *c,
    uint32_t log_n_hashes,
    mithril_sec_profile_t profile,
    uint32_t pow_bits_override,
    uint32_t rs_mode,
    mithril_witness_mode_t wit_mode
) {
    if (!c) return 0;
    c->log_n_hashes = log_n_hashes;
    c->n_hashes     = 1u << log_n_hashes;
    c->rate_log     = 2u;
    c->leaf_lanes   = 8u;
    c->n_polys      = 3u;
    c->log_k        = log_n_hashes + 1u; /* N*16 words / 8 lanes = 2*N = 2^(log_n+1) */
    c->log_rs       = c->log_k + c->rate_log;
    c->profile      = profile;
    c->rs_mode      = rs_mode;
    c->wl_mode      = 0u;
    c->witness_mode = wit_mode;
    c->o2_backend   = MITHRIL_O2_AUTO_SM90_BMMA;
    c->use_uniform_gf32 = 1u;

    /* Match exact FRI schedule from mithril_rs32.c (+ 1M RS23 extension) */
    c->fri_arities[0] = c->fri_arities[1] = c->fri_arities[2] = c->fri_arities[3] = 1u;
    if (log_n_hashes == 13u) {
        c->n_fri_trees = 2u; c->fri_arities[0] = 8u; c->fri_arities[1] = 8u;
        c->r_stop = 7u; c->k_final = 128u;
    } else if (log_n_hashes == 14u) {
        c->n_fri_trees = 2u; c->fri_arities[0] = 8u; c->fri_arities[1] = 4u;
        c->r_stop = 6u; c->k_final = 512u;
    } else if (log_n_hashes == 16u) {
        c->n_fri_trees = 3u; c->fri_arities[0] = 8u; c->fri_arities[1] = 8u; c->fri_arities[2] = 2u;
        c->r_stop = 8u; c->k_final = 512u;
    } else if (log_n_hashes == 18u) {
        c->n_fri_trees = 3u; c->fri_arities[0] = 8u; c->fri_arities[1] = 8u; c->fri_arities[2] = 8u;
        c->r_stop = 10u; c->k_final = 512u;
    } else if (log_n_hashes == 20u) {
        c->n_fri_trees = 4u; c->fri_arities[0] = 8u; c->fri_arities[1] = 8u; c->fri_arities[2] = 8u; c->fri_arities[3] = 2u;
        c->r_stop = 11u; c->k_final = 1024u;
    } else {
        return 0;
    }

    if (profile == MITHRIL_PROFILE_DIAG_156Q) {
        c->field_bytes   = 32u;
        c->digest_bytes  = 32u;
        c->n_queries     = 156u;
        c->pow_bits      = pow_bits_override;
        c->profile_label = "DIAG-156Q (32B field, 32B digest — performance control)";
    } else if (profile == MITHRIL_PROFILE_PQ_PROVISIONAL_A) {
        c->field_bytes   = 64u;
        c->digest_bytes  = 48u;
        c->n_queries     = 272u;
        c->pow_bits      = (pow_bits_override > 0u) ? pow_bits_override : 20u;
        c->profile_label = "PROVISIONAL-PQ-A (64B field, 48B digest, 272q+pow — UNPROVEN QROM)";
    } else {
        c->field_bytes   = 64u;
        c->digest_bytes  = 64u;
        c->n_queries     = 416u;
        c->pow_bits      = pow_bits_override;
        c->profile_label = "PROVISIONAL-PQ-B (64B field, 64B digest, 416q — UNPROVEN QROM)";
    }
    return 1;
}

#ifdef __cplusplus
}
#endif

#endif /* MITHRIL_CUDA_CONFIG_H */
