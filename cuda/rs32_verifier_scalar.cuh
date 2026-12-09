#ifndef MITHRIL_RS32_VERIFIER_SCALAR_CUH
#define MITHRIL_RS32_VERIFIER_SCALAR_CUH

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include "../mithril_protocol_profile.h"
#include "bf_arith.cuh"
#include "rs32_commit.cuh"
#include "rs32_stages345.cuh"
#include "mithril_a3b_binding.h"

/* ============================================================================
 * Independent Pure-Scalar RS32 Verifier (Zero AVX-512, Independent Bitwise GF128)
 *
 * Designed to verify serialized Mithril RS32 proofs at ALL scales
 * (8K/RS16, 16K/RS17, 64K/RS19, 262K/RS21) on ANY host CPU (x86-64/ARM64),
 * using independent bitwise bf128_mul_ref (NOT bf128_mul_karatsuba) so that
 * shared fast-arithmetic bugs cannot mask errors between prover and verifier.
 *
 * Enforces caller-supplied mithril_protocol_profile_t BEFORE decoding body.
 * ============================================================================ */

/* Independent GF(2^256) arithmetic built strictly on bitwise bf128_mul_ref */
static inline bf256_t vref_add(bf256_t a, bf256_t b) {
    bf256_t r; r.lo = bf128_add(a.lo, b.lo); r.hi = bf128_add(a.hi, b.hi); return r;
}
static inline bf256_t vref_zero(void) { bf256_t r = { bf128_zero(), bf128_zero() }; return r; }
static inline bf256_t vref_one(void)  { bf256_t r = { bf128_one(),  bf128_zero() }; return r; }
static inline bf256_t vref_from_base(bf128_t x) { bf256_t r = { x, bf128_zero() }; return r; }
static inline int vref_eq(bf256_t a, bf256_t b) { return bf128_eq(a.lo, b.lo) && bf128_eq(a.hi, b.hi); }

static inline bf256_t vref_mul_base(bf256_t a, bf128_t b) {
    bf256_t r;
    r.lo = bf128_mul_ref(a.lo, b);
    r.hi = bf128_mul_ref(a.hi, b);
    return r;
}

static inline bf256_t vref_mul(bf256_t a, bf256_t b, bf128_t tau) {
    bf128_t m0 = bf128_mul_ref(a.lo, b.lo);
    bf128_t m1 = bf128_mul_ref(a.hi, b.hi);
    bf128_t ms = bf128_mul_ref(bf128_add(a.lo, a.hi), bf128_add(b.lo, b.hi));
    bf256_t r;
    r.lo = bf128_add(m0, bf128_mul_ref(m1, tau));
    r.hi = bf128_add(ms, m0);
    return r;
}

static inline bf256_t vref_sq(bf256_t a, bf128_t tau) {
    bf128_t l2 = bf128_mul_ref(a.lo, a.lo);
    bf128_t h2 = bf128_mul_ref(a.hi, a.hi);
    bf256_t r;
    r.lo = bf128_add(l2, bf128_mul_ref(h2, tau));
    r.hi = h2;
    return r;
}

static inline bf256_t vref_inv(bf256_t a, bf128_t tau) {
    /* (a0 + a1*Z)^(-1) = (a0 + a1 + a1*Z) / (a0^2 + a0*a1 + tau*a1^2) */
    bf128_t a0 = a.lo, a1 = a.hi;
    bf128_t norm = bf128_add(bf128_add(bf128_mul_ref(a0, a0), bf128_mul_ref(a0, a1)),
                             bf128_mul_ref(tau, bf128_mul_ref(a1, a1)));
    /* Independent bitwise GF(2^128) inverse via Fermat a^(2^128 - 2) using bf128_mul_ref */
    bf128_t cur = bf128_mul_ref(norm, norm), inv_n = cur;
    for (int i = 2; i < 128; i++) { cur = bf128_mul_ref(cur, cur); inv_n = bf128_mul_ref(inv_n, cur); }
    bf256_t r;
    r.lo = bf128_mul_ref(bf128_add(a0, a1), inv_n);
    r.hi = bf128_mul_ref(a1, inv_n);
    return r;
}

static inline bf256_t vref_sigma_pow(bf256_t x, int k, bf128_t tau) {
    int m = ((k % 256) + 256) % 256;
    bf256_t cur = x;
    for (int i = 0; i < m; i++) cur = vref_sq(cur, tau);
    return cur;
}

static inline uint8_t vref_aes_linear(uint8_t x) {
    uint8_t r = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t b = ((x >> i) & 1u) ^ ((x >> ((i + 4) & 7)) & 1u) ^ ((x >> ((i + 5) & 7)) & 1u) ^
                    ((x >> ((i + 6) & 7)) & 1u) ^ ((x >> ((i + 7) & 7)) & 1u);
        r |= (uint8_t)(b << i);
    }
    return r;
}

static inline int vref_gf128_trace(bf128_t x) {
    /* Exact absolute trace for GF(2)[x]/(x^128 + x^7 + x^2 + x + 1): Tr(x) = x_121 ^ x_127 */
    return (int)(((x.w[3] >> 25) ^ (x.w[3] >> 31)) & 1u);
}

static inline void vref_build_eq_lsb(const bf256_t *z, int n, bf256_t *out, bf128_t tau) {
    out[0] = vref_one();
    for (int i = 0; i < n; i++) {
        uint32_t half = 1u << i;
        bf256_t zi = z[i], z1 = vref_add(vref_one(), zi);
        for (uint32_t j = 0; j < half; j++) {
            bf256_t v = out[j];
            out[j]        = vref_mul(v, z1, tau);
            out[j + half] = vref_mul(v, zi, tau);
        }
    }
}

/* Wire reader */
typedef struct { const uint8_t *buf; size_t len, pos; } vref_reader_t;
static inline int vref_get(vref_reader_t *r, void *dst, size_t n) {
    if (r->pos + n > r->len) return 0;
    memcpy(dst, r->buf + r->pos, n);
    r->pos += n;
    return 1;
}

static inline int vref_cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static inline uint32_t vref_dedup_sort(const uint32_t *in, int n, uint32_t *out) {
    if (n <= 0) return 0;
    memcpy(out, in, (size_t)n * sizeof(uint32_t));
    qsort(out, (size_t)n, sizeof(uint32_t), vref_cmp_u32);
    uint32_t u = 1;
    for (int i = 1; i < n; i++) if (out[i] != out[u - 1]) out[u++] = out[i];
    return u;
}

/* Exact RS32 wire header (matches mithril_rs32.c rs32_proto_hdr_t, 52 bytes) */
typedef struct {
    uint32_t n_hashes;
    uint32_t log_interleave;
    uint32_t log_k;
    uint32_t log_rs;
    uint32_t n_queries;
    uint32_t pow_bits;
    uint32_t wl_mode;
    uint32_t rs_mode;
    uint32_t n_fri_trees;
    uint32_t fri_arity[3];
    uint32_t k_final;
} vref_rs32_hdr_t;

static inline int vref_rs_n_scalars(int rs_mode) {
    return (rs_mode == 4) ? 7 : (rs_mode == 3) ? 13 : 128;
}

/* Build canonical verifier-controlled profile for RS32 at log_n in {13, 14, 16, 18} */
static inline mithril_protocol_profile_t vref_rs32_make_profile(
    uint32_t log_n, uint32_t min_queries, uint32_t min_pow, uint32_t wl_mode, uint32_t rs_mode
) {
    mithril_protocol_profile_t p; memset(&p, 0, sizeof(p));
    p.expected_wire_version      = MITHRIL_WIRE_RS32_V1;
    p.expected_field_bits        = 256u;
    p.expected_base_field_bits   = 128u;
    p.expected_commit_field_bits = 32u;
    p.expected_hash_id           = MITHRIL_HASH_BLAKE3_STD;
    p.expected_digest_bytes      = 32u;
    p.expected_n_hashes          = 1u << log_n;
    p.expected_log_interleave    = 3u; /* constant 8 lanes => 768 B narrow leaf at ALL scales! */
    p.expected_log_k             = log_n + 1u;
    p.expected_log_rs            = log_n + 3u;
    p.expected_leaf_bytes        = 768u;
    p.expected_fri_arities[0] = p.expected_fri_arities[1] = p.expected_fri_arities[2] = p.expected_fri_arities[3] = 1u;
    if (log_n == 13u) {
        p.expected_n_fri_trees = 2u; p.expected_fri_arities[0] = 8u; p.expected_fri_arities[1] = 8u; p.expected_k_final = 128u;
    } else if (log_n == 14u) {
        p.expected_n_fri_trees = 2u; p.expected_fri_arities[0] = 8u; p.expected_fri_arities[1] = 4u; p.expected_k_final = 512u;
    } else if (log_n == 16u) {
        p.expected_n_fri_trees = 3u; p.expected_fri_arities[0] = 8u; p.expected_fri_arities[1] = 8u; p.expected_fri_arities[2] = 2u; p.expected_k_final = 512u;
    } else if (log_n == 18u) {
        p.expected_n_fri_trees = 3u; p.expected_fri_arities[0] = 8u; p.expected_fri_arities[1] = 8u; p.expected_fri_arities[2] = 8u; p.expected_k_final = 512u;
    }
    p.min_n_queries    = min_queries;
    p.max_n_queries    = 256u;
    p.min_pow_bits     = min_pow;
    p.expected_wl_mode = wl_mode;
    p.expected_rs_mode = rs_mode;
    return p;
}

static inline void vref_build_c_rs(int rs_mode, const bf256_t gam[7], bf256_t c[128], bf128_t tau) {
    static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
    int ns = (rs_mode == 4) ? 7 : 3;
    const int *gs = (rs_mode == 4) ? g4 : g3;
    c[0] = vref_one(); int cur_n = 1;
    for (int st = ns - 1; st >= 0; st--) {
        int g = gs[st], b = cur_n; bf256_t gp[16]; gp[0] = vref_one();
        for (int j = 1; j < g; j++) gp[j] = vref_mul(gp[j - 1], gam[st], tau);
        for (int j = 1; j < g; j++) {
            bf256_t sig_g[64];
            if (b == 1) sig_g[0] = gp[j];
            else {
                bf256_t cur = vref_sigma_pow(gp[j], 256 - (b - 1), tau);
                for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = vref_sq(cur, tau); }
            }
            for (int k = 0; k < b; k++) c[j * b + k] = vref_mul(c[k], sig_g[k], tau);
        }
        cur_n *= g;
    }
}

/* Independent pure-scalar RS32 lossless verifier (supports wl_mode = 0..3 and 4=A3-ModeB TX batch)!
 * Returns 1 on PASS (*err_code = 0), 0 on FAIL (*err_code != 0). */
static int rs32_verify_independent_scalar_a3b(
    const uint8_t *wire, size_t wire_len,
    const mithril_protocol_profile_t *prof,
    const mithril_a3b_public_batch_t *pub_batch, /* required iff wl_mode == 4 */
    int *err_code
) {
    vref_reader_t r = { wire, wire_len, 0 };
    vref_rs32_hdr_t hdr; uint64_t pow_nonce = 0;
    if (!vref_get(&r, &hdr, sizeof(hdr)) || !vref_get(&r, &pow_nonce, 8)) { *err_code = 101; return 0; }

    /* Derive FRI schedule from expected geometry, validate canonical header BEFORE body decode! */
    uint32_t log_n = 0;
    while (log_n < 30u && (1u << log_n) < hdr.n_hashes) log_n++;
    mithril_canonical_hdr_t chdr; memset(&chdr, 0, sizeof(chdr));
    chdr.wire_version      = MITHRIL_WIRE_RS32_V1;
    chdr.field_bits        = 256u;
    chdr.base_field_bits   = 128u;
    chdr.commit_field_bits = 32u;
    chdr.hash_id           = MITHRIL_HASH_BLAKE3_STD;
    chdr.digest_bytes      = 32u;
    chdr.n_hashes          = hdr.n_hashes;
    chdr.log_interleave    = hdr.log_interleave;
    chdr.log_k             = hdr.log_k;
    chdr.log_rs            = hdr.log_rs;
    chdr.leaf_bytes        = 768u;
    chdr.n_fri_trees       = hdr.n_fri_trees;
    chdr.fri_arities[0] = hdr.fri_arity[0];
    chdr.fri_arities[1] = hdr.fri_arity[1];
    chdr.fri_arities[2] = hdr.fri_arity[2];
    chdr.fri_arities[3] = 1u;
    int r_stop = (log_n == 13u) ? 7 : (log_n == 14u) ? 6 : (log_n == 16u) ? 8 : 10;
    chdr.k_final   = hdr.k_final;
    chdr.n_queries = hdr.n_queries;
    chdr.pow_bits  = hdr.pow_bits;
    chdr.wl_mode   = hdr.wl_mode;
    chdr.rs_mode   = hdr.rs_mode;
    if (!mithril_profile_validate_hdr(&chdr, prof, err_code)) return 0;
    if (hdr.wl_mode > 5u || ((hdr.wl_mode == 4u || hdr.wl_mode == 5u) && !pub_batch)) { *err_code = 102; return 0; }

    const int n_queries = (int)hdr.n_queries, pow_bits = (int)hdr.pow_bits;
    const int wl_mode   = (int)hdr.wl_mode,   rs_mode  = (int)hdr.rs_mode;
    const int is_a3     = (wl_mode == 4 || wl_mode == 5);
    const int log_hh    = (int)log_n - 7;
    const int log_zc    = 6 + 7 + log_hh;        /* 6 + log_n */
    const int log_outer = 11 + log_hh;           /* 4 + log_n */
    const int log_k     = (int)hdr.log_k;
    const int log_rs    = (int)hdr.log_rs;
    const int n_fri_trees = (int)hdr.n_fri_trees;
    const uint32_t k_final = hdr.k_final, n_final = 4u * k_final;
    const uint32_t n_leaves0 = 1u << (log_rs - 1);

    /* Validate public A3 Mode B (wl=4) / A3 Direct (wl=5) transaction batch BEFORE touching proof body! */
    uint8_t stmt_hash[32]; memset(stmt_hash, 0, sizeof(stmt_hash));
    uint8_t (*a3b_residuals)[128] = NULL;
    if (is_a3) {
        rank_codec_t *codec = (rank_codec_t *)malloc(sizeof(rank_codec_t));
        if (!codec) { *err_code = 402; return 0; }
        rank_codec_init(codec, MITHRIL_A3B_DEPTH, MITHRIL_A3B_CAP, MITHRIL_A3B_K, MITHRIL_A3B_U, MITHRIL_A3B_RANK_BITS);
        a3b_residuals = (uint8_t (*)[128])malloc((size_t)pub_batch->n_sigs * 128u);
        int vok = (a3b_residuals != NULL) && (wl_mode == 5
            ? mithril_a3d_validate_and_hash_batch(pub_batch, hdr.n_hashes, codec, a3b_residuals, stmt_hash, err_code)
            : mithril_a3b_validate_and_hash_batch(pub_batch, hdr.n_hashes, codec, a3b_residuals, stmt_hash, err_code));
        free(codec);
        if (!vok) { free(a3b_residuals); return 0; }
    }

    /* Initialize algebraic tables */
    bf128_t tau = bf128_find_tau();
    rs32_tables_t T;
    if (!rs32_tables_init(&T, (uint32_t)log_k, (uint32_t)log_rs)) { free(a3b_residuals); *err_code = 199; return 0; }

    /* Decode proof body */
    bf256_t zc_q0[32], zc_qinf[32], U_claim[10], bind_s0[7], bind_s2[7], rs_data[128];
    bf256_t wsc_s0[32], wsc_s2[32], t_claim[3], fsc_s0[32], fsc_s2[32];
    uint8_t commit_root[32], fri_roots[4][32];
    bf256_t *a_final = (bf256_t *)malloc((size_t)k_final * sizeof(bf256_t));
    if (!vref_get(&r, zc_q0, (size_t)log_zc * 32u) ||
        !vref_get(&r, zc_qinf, (size_t)log_zc * 32u) ||
        !vref_get(&r, U_claim, 10u * 32u) ||
        (is_a3 && (!vref_get(&r, bind_s0, 7u * 32u) || !vref_get(&r, bind_s2, 7u * 32u))) ||
        !vref_get(&r, rs_data, (size_t)vref_rs_n_scalars(rs_mode) * 32u) ||
        !vref_get(&r, wsc_s0, (size_t)log_outer * 32u) ||
        !vref_get(&r, wsc_s2, (size_t)log_outer * 32u) ||
        !vref_get(&r, t_claim, 3u * 32u) ||
        !vref_get(&r, fsc_s0, (size_t)log_k * 32u) ||
        !vref_get(&r, fsc_s2, (size_t)log_k * 32u) ||
        !vref_get(&r, commit_root, 32u) ||
        !vref_get(&r, fri_roots, (size_t)n_fri_trees * 32u) ||
        !vref_get(&r, a_final, (size_t)k_final * 32u)) {
        free(a3b_residuals); free(a_final); rs32_tables_free(&T); *err_code = 103; return 0;
    }

    /* Replay Fiat-Shamir (geometry header absorbed BEFORE commit_root!) */
    mithril_fs_t fs; mithril_fs_init(&fs, "MITHRIL-RS32-V1");
    mithril_fs_absorb(&fs, &hdr, sizeof(hdr));
    mithril_fs_absorb(&fs, commit_root, 32);
    if (is_a3) mithril_fs_absorb(&fs, stmt_hash, 32);

    /* Stage 3A Zerocheck replay (lockstep with 7-round lane-binding sumcheck for wl_mode == 4/5) */
    bf256_t r_zc[32], z_zc[32], alpha_e = vref_zero();
    for (int k = 0; k < log_zc; k++) r_zc[k] = mithril_fs_squeeze_fe(&fs, 10u + (uint32_t)k);
    bf256_t gamma = mithril_fs_squeeze_fe(&fs, 50), gam[10], gp = vref_one();
    for (int j = 0; j < 10; j++) { gam[j] = gp; gp = vref_mul(gp, gamma, tau); }

    bf256_t zc_claim = vref_zero(), K_carry = vref_one();
    for (int k = 0; k < log_zc; k++) {
        if (is_a3 && k == 6) alpha_e = mithril_fs_squeeze_fe(&fs, 60);
        bf256_t q_ep = zc_q0[k], qinf = zc_qinf[k];
        int use_alt = vref_eq(r_zc[k], vref_zero());
        bf256_t q0 = use_alt ? zc_claim : q_ep;
        bf256_t q1 = use_alt ? q_ep
            : vref_mul(vref_add(zc_claim, vref_mul(vref_add(vref_one(), r_zc[k]), q0, tau)), vref_inv(r_zc[k], tau), tau);
        if (k == 0 && (!vref_eq(q0, vref_zero()) || !vref_eq(q1, vref_zero()))) {
            free(a3b_residuals); free(a_final); rs32_tables_free(&T); *err_code = 1; return 0;
        }
        bf256_t msg[2] = { q_ep, qinf }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        if (is_a3 && k >= 6 && k < 13) {
            bf256_t bmsg[2] = { bind_s0[k - 6], bind_s2[k - 6] };
            mithril_fs_absorb(&fs, bmsg, sizeof(bmsg));
        }
        bf256_t z = mithril_fs_squeeze_fe(&fs, 100u + (uint32_t)k); z_zc[k] = z;
        zc_claim = vref_add(vref_add(vref_mul(vref_add(vref_one(), z), q0, tau), vref_mul(z, q1, tau)),
                            vref_mul(vref_add(vref_sq(z, tau), z), qinf, tau));
        if (k >= 13) K_carry = vref_mul(K_carry, use_alt ? vref_add(vref_one(), z) : vref_mul(z, vref_inv(r_zc[k], tau), tau), tau);
    }
    mithril_fs_absorb(&fs, U_claim, 10u * 32u);

    /* Stage 4: Build Grøstl basis & trace-dual basis */
    bf128_t theta = MITHRIL_IOTA16_BASIS[8];
    uint8_t sq_u8[256], sr_u8[256];
    for (int b = 0; b < 256; b++) {
        uint8_t x = (uint8_t)b;
        sq_u8[b] = bf8_mul(x, x);
        uint8_t s = x; for (int k = 0; k < 7; k++) s = bf8_mul(s, s);
        sr_u8[b] = s;
    }
    auto iota8_e = [&](uint8_t v) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int b = 0; b < 8; b++) if ((v >> b) & 1u) acc = bf128_add(acc, MITHRIL_IOTA16_BASIS[b]);
        return acc;
    };
    bf128_t b1_sq[8], b1_sr[8], omega_tilde[8], b2_sr[8];
    for (int b = 0; b < 8; b++) {
        b1_sq[b] = iota8_e(sq_u8[1u << b]);
        b1_sr[b] = iota8_e(sr_u8[1u << b]);
        omega_tilde[b] = iota8_e(vref_aes_linear((uint8_t)(1u << b)));
        bf128_t om = omega_tilde[b];
        for (int k = 0; k < 7; k++) om = bf128_mul_ref(om, om);
        b2_sr[b] = om;
    }
    bf128_t a5_sr = iota8_e(sr_u8[0xA5]);

    /* Trace-dual basis of g_beta (T.beta) */
    uint64_t A[128][2], I[128][2]; memset(A, 0, sizeof(A)); memset(I, 0, sizeof(I));
    for (int i = 0; i < 128; i++) {
        I[i][i >> 6] = 1ULL << (i & 63);
        for (int j = 0; j < 128; j++)
            if (vref_gf128_trace(bf128_mul_ref(T.beta[i], T.beta[j]))) A[i][j >> 6] |= 1ULL << (j & 63);
    }
    for (int col = 0; col < 128; col++) {
        int piv = -1;
        for (int row = col; row < 128; row++) if ((A[row][col >> 6] >> (col & 63)) & 1ULL) { piv = row; break; }
        if (piv < 0) { free(a_final); rs32_tables_free(&T); *err_code = 198; return 0; }
        if (piv != col) {
            uint64_t t0=A[col][0],t1=A[col][1]; A[col][0]=A[piv][0]; A[col][1]=A[piv][1]; A[piv][0]=t0; A[piv][1]=t1;
            t0=I[col][0]; t1=I[col][1]; I[col][0]=I[piv][0]; I[col][1]=I[piv][1]; I[piv][0]=t0; I[piv][1]=t1;
        }
        for (int row = 0; row < 128; row++) if (row != col && ((A[row][col >> 6] >> (col & 63)) & 1ULL)) {
            A[row][0]^=A[col][0]; A[row][1]^=A[col][1]; I[row][0]^=I[col][0]; I[row][1]^=I[col][1];
        }
    }
    bf128_t beta_dual[128];
    for (int j = 0; j < 128; j++) {
        bf128_t d = bf128_zero();
        for (int k = 0; k < 128; k++) if ((I[j][k >> 6] >> (k & 63)) & 1ULL) d = bf128_add(d, T.beta[k]);
        beta_dual[j] = d;
    }

    /* Stage 4 weights */
    bf256_t eta = mithril_fs_squeeze_fe(&fs, 200);
    bf256_t kappa_l = (wl_mode != 0) ? mithril_fs_squeeze_fe(&fs, 205) : vref_zero();
    bf256_t tau_l   = (wl_mode != 0) ? mithril_fs_squeeze_fe(&fs, 206) : vref_zero();
    (void)kappa_l; (void)tau_l; /* wl_mode == 0 primary path; wl_mode 1..3 checked below */
    bf256_t ep_arr[12], epc = vref_one();
    for (int i = 0; i < 12; i++) { ep_arr[i] = epc; epc = vref_mul(epc, eta, tau); }
    bf256_t d_w = ep_arr[10], kap = ep_arr[11];
    bf256_t tj[10], tWj[10];
    for (int j = 0; j < 10; j++) { tj[j] = vref_mul(d_w, gam[j], tau); tWj[j] = vref_mul(tj[j], K_carry, tau); }

    bf256_t eq_c[64], W_mix[64], W_mix_sr[64];
    vref_build_eq_lsb(z_zc, 6, eq_c, tau);
    static const uint8_t CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            bf256_t w1 = vref_zero(), wsr = vref_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t mc = CIRC[(k - i + 8) & 7];
                w1  = vref_add(w1,  vref_mul_base(eq_c[8 * col_dst + i], iota8_e(mc)));
                wsr = vref_add(wsr, vref_mul_base(eq_c[8 * col_dst + i], iota8_e(sr_u8[mc])));
            }
            W_mix[c_src] = w1; W_mix_sr[c_src] = wsr;
        }
    }

    bf256_t c_b1_z[12], c_b1sq_z[12], c_b1sr_z[12], c_m1_z[12], c_b1_r[12], c_b1sr_r[12], c_msr_r[12];
    for (int s = 0; s < 12; s++) {
        c_b1_z[s]=c_b1sq_z[s]=c_b1sr_z[s]=c_m1_z[s]=c_b1_r[s]=c_b1sr_r[s]=c_msr_r[s]=vref_zero();
    }
    c_b1_z[0] = vref_add(ep_arr[0], kap); c_b1_z[11] = kap; c_m1_z[10] = kap;
    for (int j = 0; j < 10; j++) {
        bf256_t tja = vref_mul(tj[j], U_claim[j], tau);
        c_b1sq_z[j + 1] = tja; c_b1sr_z[j + 1] = vref_mul_base(tja, theta);
        if (j + 1 < 10) c_m1_z[j + 1] = ep_arr[j + 1];
    }
    c_b1sr_r[0] = vref_mul_base(tWj[0], theta);
    for (int j = 0; j < 10; j++) {
        c_b1_r[j + 1] = tWj[j];
        if (j + 1 < 10) c_msr_r[j + 1] = vref_mul_base(tWj[j + 1], theta);
    }

    bf256_t c_pub = vref_zero();
    for (int j = 0; j < 10; j++) {
        bf256_t rcp1 = vref_zero(), rcpsr = vref_zero();
        for (int col = 0; col < 8; col++) {
            uint8_t rc = (uint8_t)((col << 4) ^ j);
            rcp1  = vref_add(rcp1,  vref_mul_base(eq_c[8 * col], iota8_e(rc)));
            rcpsr = vref_add(rcpsr, vref_mul_base(eq_c[8 * col], iota8_e(sr_u8[rc])));
        }
        if (j > 0) { rcp1 = vref_add(rcp1, vref_from_base(iota8_e(0xA5))); rcpsr = vref_add(rcpsr, vref_from_base(a5_sr)); }
        c_pub = vref_add(c_pub, vref_mul(ep_arr[j], rcp1, tau));
        c_pub = vref_add(c_pub, vref_mul(vref_mul_base(tWj[j], theta), rcpsr, tau));
    }
    c_pub = vref_add(c_pub, vref_mul(kap, vref_from_base(iota8_e(0xA5)), tau));

    bf256_t y_exp = c_pub;
    for (int j = 0; j < 10; j++) y_exp = vref_add(y_exp, vref_mul(ep_arr[j], U_claim[j], tau));
    y_exp = vref_add(y_exp, vref_mul(ep_arr[10], zc_claim, tau));

    bf256_t eq_lo[128]; vref_build_eq_lsb(z_zc + 6, 7, eq_lo, tau);

    /* wl_mode == 4 (A3 Mode B) / wl_mode == 5 (A3 Direct): public graph compilation + 7-round bind_claim replay! */
    const uint32_t n_hh_v = 1u << log_hh;
    bf256_t *W_a3b[5] = { NULL, NULL, NULL, NULL, NULL };
    if (is_a3) {
        bf128_t map_x[256];
        for (int v = 0; v < 256; v++) map_x[v] = iota8_e((uint8_t)v);
        for (int k = 0; k < 5; k++) W_a3b[k] = (bf256_t *)malloc((size_t)n_hh_v * sizeof(bf256_t));
        bf256_t S_pub_auth = vref_zero();
        if (wl_mode == 5) {
            mithril_a3d_compile_weights(pub_batch, a3b_residuals, hdr.n_hashes, alpha_e, eq_c, map_x, tau, eq_lo,
                                        W_a3b[0], W_a3b[1], W_a3b[2], W_a3b[3], W_a3b[4], &S_pub_auth);
        } else {
            mithril_a3b_compile_weights(pub_batch, a3b_residuals, eq_c, map_x, alpha_e, tau, eq_lo, hdr.n_hashes,
                                        W_a3b[0], W_a3b[1], W_a3b[2], W_a3b[3], W_a3b[4], &S_pub_auth);
        }
        free(a3b_residuals); a3b_residuals = NULL;

        bf256_t bind_claim = S_pub_auth;
        for (int b_rd = 0; b_rd < 7; b_rd++) {
            bf256_t s0b = bind_s0[b_rd], s2b = bind_s2[b_rd], s1b = vref_add(bind_claim, s0b);
            bf256_t zb  = z_zc[6 + b_rd];
            bind_claim  = vref_add(vref_add(vref_mul(vref_add(vref_one(), zb), s0b, tau), vref_mul(zb, s1b, tau)),
                                   vref_mul(vref_add(vref_sq(zb, tau), zb), s2b, tau));
        }
        y_exp = vref_add(y_exp, vref_mul(kappa_l, bind_claim, tau));
    }

    /* Ring-switch reduction */
    bf256_t wsc_claim = vref_zero(), c_frob[256], M_k[128];
    int n_frob_steps = (rs_mode == 0) ? 256 : 128;
    if (rs_mode == 0) {
        bf256_t y_got = vref_zero();
        for (int u = 0; u < 128; u++) y_got = vref_add(y_got, vref_mul(eq_lo[u], rs_data[u], tau));
        if (!vref_eq(y_got, y_exp)) { for (int k = 0; k < 5; k++) free(W_a3b[k]); free(a_final); rs32_tables_free(&T); *err_code = 3; return 0; }
        mithril_fs_absorb(&fs, rs_data, 128u * 32u);
        bf256_t alpha = mithril_fs_squeeze_fe(&fs, 210), cf = vref_one();
        for (int k = 0; k < 256; k++) { c_frob[k] = cf; cf = vref_mul(cf, alpha, tau); }
        for (int u = 0; u < 128; u++) {
            bf256_t su = rs_data[u], ph = vref_zero();
            for (int k = 0; k < 256; k++) { ph = vref_add(ph, vref_mul(c_frob[k], su, tau)); su = vref_sq(su, tau); }
            wsc_claim = vref_add(wsc_claim, vref_mul_base(ph, T.beta[u]));
        }
    } else {
        static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
        int ns = (rs_mode == 4) ? 7 : 3; const int *gs = (rs_mode == 4) ? g4 : g3;
        bf256_t Y = y_exp, gam_st[7]; int cur_n = 128, r_off = 0;
        for (int st = 0; st < ns; st++) {
            int g = gs[st], b = cur_n / g; bf256_t R0 = Y;
            for (int j = 1; j < g; j++) R0 = vref_add(R0, vref_sigma_pow(rs_data[r_off + j - 1], j * b, tau));
            mithril_fs_absorb(&fs, &rs_data[r_off], (size_t)(g - 1) * 32u);
            bf256_t gr = mithril_fs_squeeze_fe(&fs, 220u + (uint32_t)st); gam_st[st] = gr;
            bf256_t Yn = R0, gpow = gr;
            for (int j = 1; j < g; j++) { Yn = vref_add(Yn, vref_mul(gpow, rs_data[r_off + j - 1], tau)); gpow = vref_mul(gpow, gr, tau); }
            Y = Yn; r_off += (g - 1); cur_n = b;
        }
        wsc_claim = Y;
        bf256_t c_coeff[128]; vref_build_c_rs(rs_mode, gam_st, c_coeff, tau);
        bf256_t cur_g[128];
        for (int j = 0; j < 128; j++) cur_g[j] = vref_sigma_pow(eq_lo[j], 129, tau);
        for (int step = 0; step < 128; step++) {
            int k = 127 - step;
            bf256_t sg = vref_zero();
            for (int j = 0; j < 128; j++) sg = vref_add(sg, vref_mul_base(cur_g[j], beta_dual[j]));
            M_k[k] = vref_mul(c_coeff[k], sg, tau);
            if (step + 1 < 128) for (int j = 0; j < 128; j++) cur_g[j] = vref_sq(cur_g[j], tau);
        }
    }

    /* Outer Sumcheck (WSC) replay */
    bf256_t z_open[32];
    for (int rd = 0; rd < log_outer; rd++) {
        bf256_t s0v = wsc_s0[rd], s2v = wsc_s2[rd], s1v = vref_add(wsc_claim, s0v);
        bf256_t msg[3] = { s0v, s1v, s2v }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        z_open[rd] = mithril_fs_squeeze_fe(&fs, 300u + (uint32_t)rd); bf256_t z = z_open[rd];
        wsc_claim = vref_add(s0v, vref_add(vref_mul(z, vref_add(wsc_claim, s2v), tau), vref_mul(vref_sq(z, tau), s2v, tau)));
    }

    /* Succinct Frobenius check */
    bf256_t eq_b[8], eq_oc[64], eq_s[4];
    vref_build_eq_lsb(z_open, 3, eq_b, tau);
    vref_build_eq_lsb(z_open + 3, 6, eq_oc, tau);
    vref_build_eq_lsb(z_open + 9, 2, eq_s, tau);
    int p0 = (rs_mode == 0) ? 0 : 129;
    bf256_t f_b1_z[12], f_b1sq_z[12], f_b1sr_z[12], f_m1_z[12], f_b1_r[12], f_b1sr_r[12], f_msr_r[12];
    bf256_t wm1[64], wmsr[64], zc_c[6], zhz_c[16], zhr_c[16], b1[8], b1sq[8], b1sr[8], b2[8], b2sr[8];
    for (int s = 0; s < 12; s++) {
        f_b1_z[s]=vref_sigma_pow(c_b1_z[s],p0,tau); f_b1sq_z[s]=vref_sigma_pow(c_b1sq_z[s],p0,tau);
        f_b1sr_z[s]=vref_sigma_pow(c_b1sr_z[s],p0,tau); f_m1_z[s]=vref_sigma_pow(c_m1_z[s],p0,tau);
        f_b1_r[s]=vref_sigma_pow(c_b1_r[s],p0,tau); f_b1sr_r[s]=vref_sigma_pow(c_b1sr_r[s],p0,tau);
        f_msr_r[s]=vref_sigma_pow(c_msr_r[s],p0,tau);
    }
    for (int c = 0; c < 64; c++) { wm1[c]=vref_sigma_pow(W_mix[c],p0,tau); wmsr[c]=vref_sigma_pow(W_mix_sr[c],p0,tau); }
    for (int j = 0; j < 6; j++) zc_c[j] = vref_sigma_pow(z_zc[j], p0, tau);
    for (int j = 0; j < log_hh; j++) { zhz_c[j]=vref_sigma_pow(z_zc[13+j],p0,tau); zhr_c[j]=vref_sigma_pow(r_zc[13+j],p0,tau); }
    for (int b = 0; b < 8; b++) {
        b1[b]=vref_sigma_pow(vref_from_base(MITHRIL_IOTA16_BASIS[b]),p0,tau);
        b1sq[b]=vref_sigma_pow(vref_from_base(b1_sq[b]),p0,tau);
        b1sr[b]=vref_sigma_pow(vref_from_base(b1_sr[b]),p0,tau);
        b2[b]=vref_sigma_pow(vref_from_base(omega_tilde[b]),p0,tau);
        b2sr[b]=vref_sigma_pow(vref_from_base(b2_sr[b]),p0,tau);
    }

    const int log_grp = log_hh - 4;
    const uint32_t n_grps = (log_grp >= 0) ? (1u << log_grp) : 0u;
    bf256_t eq_oh_g[256], eq_oh_s[16], eq_grp_c[256], tp_c[15], kap_c = vref_zero();
    uint8_t pub_mask[15][256];
    auto vref_var_active = [](uint32_t s, uint32_t g) -> int {
        uint32_t len = 2u + ((g * 7u + 3u) % 15u);
        return (s + 1u < len) ? 1 : 0;
    };
    auto vref_merkle_dir = [](uint32_t s, uint32_t g) -> int {
        return (int)(((g * 13u + s * 5u + 1u) >> 1) & 1u);
    };
    bf256_t eq_c_c[64], A_a3b[5][256];
    if (is_a3) {
        for (int c = 0; c < 64; c++) eq_c_c[c] = vref_sigma_pow(eq_c[c], p0, tau);
    }
    if (wl_mode >= 1 && wl_mode <= 3) {
        vref_build_eq_lsb(z_open + 11, log_grp, eq_oh_g, tau);
        vref_build_eq_lsb(z_open + 11 + log_grp, 4, eq_oh_s, tau);
        kap_c = vref_sigma_pow(kappa_l, p0, tau);
        bf256_t tc = vref_one();
        for (int s = 0; s < 15; s++) { tp_c[s] = vref_sigma_pow(tc, p0, tau); tc = vref_mul(tc, tau_l, tau); }
        if (wl_mode >= 2) {
            bf256_t eq_grp[256]; vref_build_eq_lsb(z_zc + 13, log_grp, eq_grp, tau);
            for (uint32_t g = 0; g < n_grps; g++) eq_grp_c[g] = vref_sigma_pow(eq_grp[g], p0, tau);
            for (uint32_t s = 0; s < 15u; s++)
                for (uint32_t g = 0; g < n_grps; g++)
                    pub_mask[s][g] = (uint8_t)((wl_mode == 2) ? vref_var_active(s, g) : (vref_merkle_dir(s, g) == 0));
        }
    }

    bf256_t E_eval[3] = { vref_zero(), vref_zero(), vref_zero() };
    for (int step = 0; step < n_frob_steps; step++) {
        bf256_t cf = (rs_mode == 0) ? c_frob[step] : M_k[127 - step];
        bf256_t eh_z = vref_one(), eh_r = vref_one(), C1 = vref_one(), Cm1 = vref_zero(), Cmsr = vref_zero(), G_all = vref_one();
        for (int j = 0; j < log_hh; j++) {
            bf256_t tz = vref_add(vref_one(), vref_add(zhz_c[j], z_open[11 + j]));
            eh_z = vref_mul(eh_z, tz, tau);
            if (j < log_grp) G_all = vref_mul(G_all, tz, tau);
            eh_r = vref_mul(eh_r, vref_add(vref_one(), vref_add(zhr_c[j], z_open[11 + j])), tau);
        }
        for (int j = 0; j < 6; j++) C1 = vref_mul(C1, vref_add(vref_one(), vref_add(zc_c[j], z_open[3 + j])), tau);
        for (int c = 0; c < 64; c++) { Cm1 = vref_add(Cm1, vref_mul(eq_oc[c], wm1[c], tau)); Cmsr = vref_add(Cmsr, vref_mul(eq_oc[c], wmsr[c], tau)); }
        bf256_t B1=vref_zero(), B1sq=vref_zero(), B1sr=vref_zero(), B2=vref_zero(), B2sr=vref_zero();
        for (int b = 0; b < 8; b++) {
            B1=vref_add(B1,vref_mul(eq_b[b],b1[b],tau)); B1sq=vref_add(B1sq,vref_mul(eq_b[b],b1sq[b],tau));
            B1sr=vref_add(B1sr,vref_mul(eq_b[b],b1sr[b],tau)); B2=vref_add(B2,vref_mul(eq_b[b],b2[b],tau)); B2sr=vref_add(B2sr,vref_mul(eq_b[b],b2sr[b],tau));
        }
        bf256_t cz = vref_mul(cf, eh_z, tau), cr = vref_mul(cf, eh_r, tau);
        bf256_t BC1_z=vref_mul(cz,vref_mul(B1,C1,tau),tau), BC1sq_z=vref_mul(cz,vref_mul(B1sq,C1,tau),tau);
        bf256_t BC1sr_z=vref_mul(cz,vref_mul(B1sr,C1,tau),tau), BM1_z=vref_mul(cz,vref_mul(B2,Cm1,tau),tau);
        bf256_t BC1_r=vref_mul(cr,vref_mul(B1,C1,tau),tau), BC1sr_r=vref_mul(cr,vref_mul(B1sr,C1,tau),tau), BMsr_r=vref_mul(cr,vref_mul(B2sr,Cmsr,tau),tau);
        for (int m = 0; m < 3; m++) {
            bf256_t a1=vref_zero(),a1q=vref_zero(),a1s=vref_zero(),am1=vref_zero(),r1=vref_zero(),r1s=vref_zero(),ams=vref_zero();
            for (int st = 0; st < 4; st++) {
                int s = 4 * m + st;
                a1=vref_add(a1,vref_mul(eq_s[st],f_b1_z[s],tau)); a1q=vref_add(a1q,vref_mul(eq_s[st],f_b1sq_z[s],tau));
                a1s=vref_add(a1s,vref_mul(eq_s[st],f_b1sr_z[s],tau)); am1=vref_add(am1,vref_mul(eq_s[st],f_m1_z[s],tau));
                r1=vref_add(r1,vref_mul(eq_s[st],f_b1_r[s],tau)); r1s=vref_add(r1s,vref_mul(eq_s[st],f_b1sr_r[s],tau)); ams=vref_add(ams,vref_mul(eq_s[st],f_msr_r[s],tau));
            }
            bf256_t acc = vref_add(vref_add(vref_mul(a1,BC1_z,tau),vref_mul(a1q,BC1sq_z,tau)), vref_add(vref_mul(a1s,BC1sr_z,tau),vref_mul(am1,BM1_z,tau)));
            acc = vref_add(acc, vref_add(vref_mul(ams,BMsr_r,tau), vref_add(vref_mul(r1,BC1_r,tau),vref_mul(r1s,BC1sr_r,tau))));
            E_eval[m] = vref_add(E_eval[m], acc);
        }
        if (wl_mode >= 1 && wl_mode <= 3) {
            bf256_t elm0 = vref_zero(), elm1 = vref_zero(), elo = vref_zero();
            if (wl_mode == 1) {
                bf256_t sm0=vref_zero(), so=vref_zero();
                for (int s = 0; s < 15; s++) { sm0=vref_add(sm0,vref_mul(eq_oh_s[s+1],tp_c[s],tau)); so=vref_add(so,vref_mul(eq_oh_s[s],tp_c[s],tau)); }
                bf256_t kG = vref_mul(kap_c, G_all, tau); elm0 = vref_mul(kG, sm0, tau); elo = vref_mul(kG, so, tau);
            } else {
                bf256_t vg[256]; for (uint32_t g = 0; g < n_grps; g++) vg[g] = vref_mul(eq_oh_g[g], eq_grp_c[g], tau);
                bf256_t sm0=vref_zero(), sm1=vref_zero(), so=vref_zero();
                for (int s = 0; s < 15; s++) {
                    bf256_t gm = vref_zero();
                    for (uint32_t g = 0; g < n_grps; g++) if (pub_mask[s][g]) gm = vref_add(gm, vg[g]);
                    bf256_t tm_m = vref_mul(eq_oh_s[s+1], tp_c[s], tau), tm_o = vref_mul(eq_oh_s[s], tp_c[s], tau);
                    sm0 = vref_add(sm0, vref_mul(tm_m, gm, tau));
                    if (wl_mode == 2) so = vref_add(so, vref_mul(tm_o, gm, tau));
                    else { sm1 = vref_add(sm1, vref_mul(tm_m, vref_add(G_all, gm), tau)); so = vref_add(so, tm_o); }
                }
                elm0 = vref_mul(kap_c, sm0, tau);
                if (wl_mode == 2) elo = vref_mul(kap_c, so, tau);
                else { elm1 = vref_mul(kap_c, sm1, tau); elo = vref_mul(vref_mul(kap_c, G_all, tau), so, tau); }
                for (uint32_t g = 0; g < n_grps; g++) eq_grp_c[g] = vref_sq(eq_grp_c[g], tau);
            }
            if (wl_mode == 1 || wl_mode == 2) {
                bf256_t bc = vref_mul(cf, vref_mul(B1, C1, tau), tau);
                E_eval[0] = vref_add(E_eval[0], vref_mul(bc, vref_mul(eq_s[0], elm0, tau), tau));
                E_eval[2] = vref_add(E_eval[2], vref_mul(bc, vref_mul(eq_s[3], elo, tau), tau));
            } else {
                bf256_t C5 = vref_one();
                for (int j = 0; j < 5; j++) C5 = vref_mul(C5, vref_add(vref_one(), vref_add(zc_c[j], z_open[3 + j])), tau);
                bf256_t zc5_0 = vref_add(vref_one(), zc_c[5]);
                bf256_t c_lo = vref_mul(C5, vref_mul(zc5_0, vref_add(vref_one(), z_open[8]), tau), tau);
                bf256_t c_hi = vref_mul(C5, vref_mul(zc5_0, z_open[8], tau), tau);
                bf256_t cfB  = vref_mul(cf, B1, tau);
                E_eval[0] = vref_add(E_eval[0], vref_mul(cfB, vref_mul(eq_s[0], vref_add(vref_mul(elm0, c_lo, tau), vref_mul(elm1, c_hi, tau)), tau), tau));
                E_eval[2] = vref_add(E_eval[2], vref_mul(cfB, vref_mul(eq_s[3], vref_mul(elo, c_lo, tau), tau), tau));
            }
            kap_c = vref_sq(kap_c, tau); for (int s = 0; s < 15; s++) tp_c[s] = vref_sq(tp_c[s], tau);
        } else if (is_a3) {
            bf256_t cm0 = vref_zero(), cm1 = vref_zero(), cp0 = vref_zero(), cp1 = vref_zero();
            for (int c = 0; c < 25; c++) {
                cm0 = vref_add(cm0, vref_mul(eq_oc[c],      eq_c_c[c], tau));
                cm1 = vref_add(cm1, vref_mul(eq_oc[25 + c], eq_c_c[c], tau));
                cp0 = vref_add(cp0, vref_mul(eq_oc[25 + c], eq_c_c[25 + c], tau));
            }
            for (int c = 50; c < 64; c++) cp1 = vref_add(cp1, vref_mul(eq_oc[c], eq_c_c[c], tau));
            bf256_t cfB0 = vref_mul(vref_mul(cf, B1, tau), eq_s[0], tau);
            bf256_t cfB3 = vref_mul(vref_mul(cf, B1, tau), eq_s[3], tau);
            A_a3b[0][step] = vref_mul(cfB0, cm0, tau);
            A_a3b[1][step] = vref_mul(cfB0, cm1, tau);
            A_a3b[2][step] = vref_mul(cfB0, cp0, tau);
            A_a3b[3][step] = vref_mul(cfB0, cp1, tau);
            A_a3b[4][step] = vref_mul(cfB3, cm0, tau);
            for (int c = 0; c < 64; c++) eq_c_c[c] = vref_sq(eq_c_c[c], tau);
        }
        for (int s = 0; s < 12; s++) {
            f_b1_z[s]=vref_sq(f_b1_z[s],tau); f_b1sq_z[s]=vref_sq(f_b1sq_z[s],tau); f_b1sr_z[s]=vref_sq(f_b1sr_z[s],tau); f_m1_z[s]=vref_sq(f_m1_z[s],tau);
            f_b1_r[s]=vref_sq(f_b1_r[s],tau); f_b1sr_r[s]=vref_sq(f_b1sr_r[s],tau); f_msr_r[s]=vref_sq(f_msr_r[s],tau);
        }
        for (int b = 0; b < 8; b++) { b1[b]=vref_sq(b1[b],tau); b1sq[b]=vref_sq(b1sq[b],tau); b1sr[b]=vref_sq(b1sr[b],tau); b2[b]=vref_sq(b2[b],tau); b2sr[b]=vref_sq(b2sr[b],tau); }
        for (int c = 0; c < 64; c++) { wm1[c]=vref_sq(wm1[c],tau); wmsr[c]=vref_sq(wmsr[c],tau); }
        for (int j = 0; j < 6; j++) zc_c[j] = vref_sq(zc_c[j], tau);
        for (int j = 0; j < log_hh; j++) { zhz_c[j]=vref_sq(zhz_c[j],tau); zhr_c[j]=vref_sq(zhr_c[j],tau); }
    }
    if (is_a3) {
        /* GF(2)-linear Frobenius map F_k(w) = sum_step A_a3b[k][step] * sigma^{p0+step}(w) via 4-bit nibble LUTs! */
        bf256_t *eq_oh = (bf256_t *)malloc((size_t)n_hh_v * sizeof(bf256_t));
        vref_build_eq_lsb(z_open + 11, log_hh, eq_oh, tau);
        bf256_t (*F_bit)[256] = (bf256_t (*)[256])calloc(5u, 256u * sizeof(bf256_t));
        for (int bit = 0; bit < 256; bit++) {
            bf256_t eb = vref_zero();
            if (bit < 128) eb.lo.w[bit >> 5] = 1u << (bit & 31);
            else           eb.hi.w[(bit - 128) >> 5] = 1u << ((bit - 128) & 31);
            bf256_t se = vref_sigma_pow(eb, p0, tau);
            for (int step = 0; step < n_frob_steps; step++) {
                for (int k = 0; k < 5; k++)
                    F_bit[k][bit] = vref_add(F_bit[k][bit], vref_mul(A_a3b[k][step], se, tau));
                if (step + 1 < n_frob_steps) se = vref_sq(se, tau);
            }
        }
        bf256_t F_nib[64][16];
        for (int k = 0; k < 5; k++) {
            for (int n = 0; n < 64; n++) {
                F_nib[n][0] = vref_zero();
                for (int v = 1; v < 16; v++) {
                    int b0 = __builtin_ctz(v);
                    F_nib[n][v] = vref_add(F_nib[n][v ^ (1 << b0)], F_bit[k][n * 4 + b0]);
                }
            }
            bf256_t acc_k = vref_zero();
            for (uint32_t H = 0; H < n_hh_v; H++) {
                bf256_t kw = vref_mul(kappa_l, W_a3b[k][H], tau);
                bf256_t fw = vref_zero();
                for (int w = 0; w < 4; w++) {
                    uint32_t vlo = kw.lo.w[w], vhi = kw.hi.w[w];
                    for (int nb = 0; nb < 8; nb++) {
                        fw = vref_add(fw, F_nib[w * 8 + nb][(vlo >> (nb * 4)) & 15u]);
                        fw = vref_add(fw, F_nib[32 + w * 8 + nb][(vhi >> (nb * 4)) & 15u]);
                    }
                }
                acc_k = vref_add(acc_k, vref_mul(eq_oh[H], fw, tau));
            }
            if (k < 4) E_eval[0] = vref_add(E_eval[0], acc_k);
            else       E_eval[2] = vref_add(E_eval[2], acc_k);
        }
        free(F_bit); free(eq_oh);
        for (int k = 0; k < 5; k++) { free(W_a3b[k]); W_a3b[k] = NULL; }
    }
    bf256_t wsc_rhs = vref_zero();
    for (int m = 0; m < 3; m++) wsc_rhs = vref_add(wsc_rhs, vref_mul(t_claim[m], E_eval[m], tau));
    if (!vref_eq(wsc_claim, wsc_rhs)) { free(a_final); rs32_tables_free(&T); *err_code = 5; return 0; }
    mithril_fs_absorb(&fs, t_claim, 3u * 32u);

    /* Stage 5: FRI commit rounds schedule */
    int fri_commit_round[4], fri_tree_depth[4];
    {
        int cur_rd = 1;
        for (int fr = 0; fr < n_fri_trees; fr++) {
            int a = (int)chdr.fri_arities[fr];
            int log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
            fri_commit_round[fr] = cur_rd;
            fri_tree_depth[fr]   = log_rs - cur_rd - log_a;
            cur_rd += log_a;
        }
    }

    bf256_t lam_f = mithril_fs_squeeze_fe(&fs, 400), lam2_f = vref_sq(lam_f, tau);
    bf256_t fsc_claim = vref_add(t_claim[0], vref_add(vref_mul(lam_f, t_claim[1], tau), vref_mul(lam2_f, t_claim[2], tau)));
    bf256_t z_fri[32]; int fri_r = 0;
    for (int i = 0; i < log_k; i++) {
        if (i < r_stop && fri_r < n_fri_trees && i == fri_commit_round[fri_r]) {
            mithril_fs_absorb(&fs, fri_roots[fri_r], 32); fri_r++;
        }
        bf256_t s0v = fsc_s0[i], s2v = fsc_s2[i], s1v = vref_add(fsc_claim, s0v);
        bf256_t msg[3] = { s0v, s1v, s2v }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = mithril_fs_squeeze_fe(&fs, 500u + (uint32_t)i); bf256_t z = z_fri[i];
        fsc_claim = vref_add(s0v, vref_add(vref_mul(z, vref_add(fsc_claim, s2v), tau), vref_mul(vref_sq(z, tau), s2v, tau)));
        if (i + 1 == r_stop) mithril_fs_absorb(&fs, a_final, (size_t)k_final * 32u);
    }

    /* Check terminal FSC claim vs a_final */
    bf256_t eq_col_eval = vref_one();
    for (int i = 0; i < log_k; i++) eq_col_eval = vref_mul(eq_col_eval, vref_add(vref_one(), vref_add(z_open[3 + i], z_fri[i])), tau);
    bf256_t *eq_tail = (bf256_t *)malloc((size_t)k_final * sizeof(bf256_t));
    vref_build_eq_lsb(z_fri + r_stop, log_k - r_stop, eq_tail, tau);
    bf256_t c_star = vref_zero();
    for (uint32_t k = 0; k < k_final; k++) c_star = vref_add(c_star, vref_mul(a_final[k], eq_tail[k], tau));
    free(eq_tail);
    if (!vref_eq(fsc_claim, vref_mul(c_star, eq_col_eval, tau))) { free(a_final); rs32_tables_free(&T); *err_code = 8; return 0; }

    /* Compute tw_e_stage[i][pair] on-the-fly via T.wb_e (independent novel-basis evaluation!) */
    auto get_tw_e = [&](int stage_i, uint32_t pair_idx) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int m_bit = stage_i + 1; m_bit < log_rs; m_bit++) {
            if ((pair_idx >> (m_bit - stage_i - 1)) & 1u) acc = bf128_add(acc, T.wb_e[stage_i][m_bit]);
        }
        return acc;
    };

    /* Evaluate a_final on quotient domain (4 * k_final points) */
    bf256_t *F_final = (bf256_t *)malloc((size_t)n_final * sizeof(bf256_t));
    for (uint32_t cid = 0; cid < 4u; cid++) {
        bf256_t *F = F_final + cid * k_final;
        memcpy(F, a_final, (size_t)k_final * sizeof(bf256_t));
        uint32_t x_coset = cid * k_final;
        for (int i = log_k - 1; i >= r_stop; i--) {
            uint32_t s = (uint32_t)(i - r_stop), half = 1u << s, stride = half << 1;
            for (uint32_t blk = 0; blk < k_final; blk += stride) {
                bf128_t tw = get_tw_e(i, (x_coset | blk) >> (s + 1));
                for (uint32_t j = 0; j < half; j++) {
                    bf256_t u = F[blk + j], v = F[blk + j + half];
                    bf256_t a = vref_add(u, vref_mul_base(v, tw));
                    F[blk + j] = a; F[blk + j + half] = vref_add(a, v);
                }
            }
        }
    }
    free(a_final);

    /* PoW verification */
    if (pow_bits > 0) {
        uint8_t blk[64]; memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pow_nonce, 8); blk[40] = 0x80u;
        uint8_t p[64]; mithril_grostl_p512_rounds(blk, NULL, NULL, p);
        uint8_t dig[32]; for (int i = 0; i < 32; i++) dig[i] = p[i] ^ blk[i];
        uint64_t h0 = 0; memcpy(&h0, dig, 8);
        uint64_t mask = (pow_bits >= 64) ? ~0ULL : ((1ULL << pow_bits) - 1ULL);
        if ((h0 & mask) != 0ULL) { free(F_final); rs32_tables_free(&T); *err_code = 9; return 0; }
        mithril_fs_absorb(&fs, &pow_nonce, sizeof(uint64_t));
    }

    /* Full 32-bit query sampling */
    uint32_t raw_q[256], u0[256];
    for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = mithril_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (n_leaves0 - 1u);
    uint32_t nu0 = vref_dedup_sort(raw_q, n_queries, u0);

    /* Decode 768 B leaves, hash via standard BLAKE3, fold round 0 via independent BaseFold fold */
    bf256_t eq_row[8]; vref_build_eq_lsb(z_open, 3, eq_row, tau);
    bf256_t lw[3] = { vref_one(), lam_f, lam2_f };
    uint8_t l0_digs[256][32];
    bf256_t cur_vals[256];
    auto fold_ref = [&](bf256_t f0, bf256_t f1, int ri, uint32_t pair_idx, bf256_t z) -> bf256_t {
        bf128_t tw = get_tw_e(ri, pair_idx);
        bf256_t d = vref_add(f0, f1);
        bf256_t e = vref_add(f0, vref_mul_base(d, tw));
        return vref_add(e, vref_mul(z, vref_add(e, d), tau));
    };
    auto blimb_to_e = [&](const uint8_t wb[16]) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int bi = 0; bi < 16; bi++) {
            uint8_t v = wb[bi];
            for (int bit = 0; bit < 8; bit++) if ((v >> bit) & 1u) acc = bf128_add(acc, T.b32_ebasis[bi * 8 + bit]);
        }
        return acc;
    };

    for (uint32_t i = 0; i < nu0; i++) {
        uint8_t leaf[768];
        if (!vref_get(&r, leaf, 768u)) { free(F_final); rs32_tables_free(&T); *err_code = 107; return 0; }
        mithril_b3_hash_768(leaf, l0_digs[i]);
        bf256_t f0_pt[2] = { vref_zero(), vref_zero() };
        for (int p = 0; p < 3; p++) {
            for (int s = 0; s < 2; s++) {
                const uint8_t *blk = leaf + (p * 2 + s) * 128;
                bf256_t pv = vref_zero();
                for (int l = 0; l < 8; l++) {
                    uint8_t wb[16];
                    memcpy(wb +  0, blk +  0 + 4*l, 4); memcpy(wb +  4, blk + 32 + 4*l, 4);
                    memcpy(wb +  8, blk + 64 + 4*l, 4); memcpy(wb + 12, blk + 96 + 4*l, 4);
                    pv = vref_add(pv, vref_mul_base(eq_row[l], blimb_to_e(wb)));
                }
                f0_pt[s] = vref_add(f0_pt[s], vref_mul(lw[p], pv, tau));
            }
        }
        cur_vals[i] = fold_ref(f0_pt[0], f0_pt[1], 0, u0[i], z_fri[0]);
    }

    /* Verify tree0 canonical multiproof */
    {
        uint32_t cur_i[256], nxt_i[256], nc = nu0;
        uint8_t  cur_d[256][32], nxt_d[256][32];
        memcpy(cur_i, u0, (size_t)nc * sizeof(uint32_t));
        memcpy(cur_d, l0_digs, (size_t)nc * 32u);
        for (int d = 0; d < log_rs - 1; d++) {
            uint32_t nn = 0;
            for (uint32_t i = 0; i < nc; ) {
                uint32_t idx = cur_i[i], sib = idx ^ 1u; uint8_t sdig[32];
                int paired = (i + 1 < nc && cur_i[i + 1] == sib);
                if (paired) { memcpy(sdig, cur_d[i + 1], 32); }
                else        { if (!vref_get(&r, sdig, 32)) { free(F_final); rs32_tables_free(&T); *err_code = 108; return 0; } }
                if ((idx & 1u) == 0u) mithril_b3_hash_parent(cur_d[i], sdig, nxt_d[nn]);
                else                  mithril_b3_hash_parent(sdig, cur_d[i], nxt_d[nn]);
                nxt_i[nn++] = idx >> 1;
                i += paired ? 2u : 1u;
            }
            memcpy(cur_i, nxt_i, (size_t)nn * sizeof(uint32_t));
            memcpy(cur_d, nxt_d, (size_t)nn * 32u); nc = nn;
        }
        if (nc != 1 || memcmp(cur_d[0], commit_root, 32) != 0) { free(F_final); rs32_tables_free(&T); *err_code = 10; return 0; }
    }

    /* Verify grouped FRI trees */
    uint32_t prev_pos[256], n_prev = nu0;
    memcpy(prev_pos, u0, (size_t)n_prev * sizeof(uint32_t));
    for (int fr = 0; fr < n_fri_trees; fr++) {
        int a = (int)chdr.fri_arities[fr];
        int log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
        int f_rd0 = fri_commit_round[fr];
        uint32_t grp_raw[256], grp_u[256];
        for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> log_a;
        uint32_t ng = vref_dedup_sort(grp_raw, (int)n_prev, grp_u);
        uint8_t f_digs[256][32];
        bf256_t nxt_vals[256];
        for (uint32_t gi = 0; gi < ng; gi++) {
            uint32_t g = grp_u[gi]; bf256_t leaf[8]; uint8_t known = 0;
            for (uint32_t i = 0; i < n_prev; i++) if ((prev_pos[i] >> log_a) == g) {
                int s = (int)(prev_pos[i] & (uint32_t)(a - 1));
                leaf[s] = cur_vals[i]; known |= (uint8_t)(1u << s);
            }
            for (int s = 0; s < a; s++) if (!((known >> s) & 1u)) {
                if (!vref_get(&r, &leaf[s], 32u)) { free(F_final); rs32_tables_free(&T); *err_code = 109; return 0; }
            }
            mithril_b3_hash_fri_group(leaf, a, f_digs[gi]);
            bf256_t tmp[8]; memcpy(tmp, leaf, (size_t)a * sizeof(bf256_t));
            int cur_a = a;
            for (int step = 0; step < log_a; step++) {
                int half = cur_a >> 1;
                for (int k = 0; k < half; k++)
                    tmp[k] = fold_ref(tmp[2*k], tmp[2*k + 1], f_rd0 + step, (g * (uint32_t)half) + (uint32_t)k, z_fri[f_rd0 + step]);
                cur_a = half;
            }
            nxt_vals[gi] = tmp[0];
        }
        uint32_t cur_i[256], nxt_i[256], nc = ng;
        uint8_t  cur_d[256][32], nxt_d[256][32];
        memcpy(cur_i, grp_u, (size_t)nc * sizeof(uint32_t));
        memcpy(cur_d, f_digs, (size_t)nc * 32u);
        for (int d = 0; d < fri_tree_depth[fr]; d++) {
            uint32_t nn = 0;
            for (uint32_t i = 0; i < nc; ) {
                uint32_t idx = cur_i[i], sib = idx ^ 1u; uint8_t sdig[32];
                int paired = (i + 1 < nc && cur_i[i + 1] == sib);
                if (paired) { memcpy(sdig, cur_d[i + 1], 32); }
                else        { if (!vref_get(&r, sdig, 32)) { free(F_final); rs32_tables_free(&T); *err_code = 110; return 0; } }
                if ((idx & 1u) == 0u) mithril_b3_hash_parent(cur_d[i], sdig, nxt_d[nn]);
                else                  mithril_b3_hash_parent(sdig, cur_d[i], nxt_d[nn]);
                nxt_i[nn++] = idx >> 1;
                i += paired ? 2u : 1u;
            }
            memcpy(cur_i, nxt_i, (size_t)nn * sizeof(uint32_t));
            memcpy(cur_d, nxt_d, (size_t)nn * 32u); nc = nn;
        }
        if (nc != 1 || memcmp(cur_d[0], fri_roots[fr], 32) != 0) { free(F_final); rs32_tables_free(&T); *err_code = 11 + fr; return 0; }
        memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
        memcpy(cur_vals, nxt_vals, (size_t)ng * sizeof(bf256_t));
    }

    /* Final terminal trajectory check against F_final[prev_pos[i]] */
    for (uint32_t i = 0; i < n_prev; i++) {
        if (!vref_eq(cur_vals[i], F_final[prev_pos[i]])) { free(F_final); rs32_tables_free(&T); *err_code = 20; return 0; }
    }
    free(F_final);
    rs32_tables_free(&T);
    if (r.pos != wire_len) { *err_code = 111; return 0; }
    *err_code = 0;
    return 1;
}

static inline int rs32_verify_independent_scalar(
    const uint8_t *wire, size_t wire_len,
    const mithril_protocol_profile_t *prof, int *err_code
) {
    return rs32_verify_independent_scalar_a3b(wire, wire_len, prof, NULL, err_code);
}

#endif /* MITHRIL_RS32_VERIFIER_SCALAR_CUH */
