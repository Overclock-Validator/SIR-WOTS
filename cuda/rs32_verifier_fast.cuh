#ifndef MITHRIL_RS32_VERIFIER_FAST_CUH
#define MITHRIL_RS32_VERIFIER_FAST_CUH

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include "rs32_verifier_scalar.cuh"

/* ============================================================================
 * Fast Pre-Initialized CPU RS32 Verifier
 *
 * Separates one-time static setup (rs32_tables_init + trace-dual basis +
 * Grøstl basis maps, which caused ~950 ms of the ~1,000 ms in the naive
 * uncached bitwise scalar verifier!) from per-proof verification using
 * Karatsuba GF(2^128) multiplication (bf128_mul_karatsuba / bf256_mul).
 *
 * Supports ALL wl_mode in {0=Indep, 1=Fixed16, 2=VarLen, 3=BinaryMerkle}.
 * ============================================================================ */

struct rs32_fast_verifier_ctx_t {
    uint32_t log_k, log_rs;
    bf128_t tau;
    rs32_tables_t T;
    bf128_t beta_dual[128];
    bf128_t b1_sq[8], b1_sr[8], omega_tilde[8], b2_sr[8], a5_sr;
    uint8_t sq_u8[256], sr_u8[256];
    bf128_t iota8_tab[256];
    bf128_t blimb_byte_tab[16][256];
    bf128_t sq_bit[128][128]; /* sq_bit[step][b] = sigma^{step+1}(x^b) = sigma^{129+step}(x^b) in GF(2^128) */
    bf128_t frob_u_c[128];    /* sigma^{129+step}(u) = u + frob_u_c[step] */
    rank_codec_t *a3b_codec;

    void init(uint32_t lk, uint32_t lrs) {
        log_k = lk; log_rs = lrs;
        tau = bf128_find_tau();
        rs32_tables_init(&T, log_k, log_rs);

        for (int b = 0; b < 256; b++) {
            uint8_t x = (uint8_t)b;
            sq_u8[b] = bf8_mul(x, x);
            uint8_t s = x; for (int k = 0; k < 7; k++) s = bf8_mul(s, s);
            sr_u8[b] = s;
            bf128_t acc = bf128_zero();
            for (int bit = 0; bit < 8; bit++) if ((x >> bit) & 1u) acc = bf128_add(acc, MITHRIL_IOTA16_BASIS[bit]);
            iota8_tab[b] = acc;
        }
        for (int b = 0; b < 8; b++) {
            b1_sq[b] = iota8_tab[sq_u8[1u << b]];
            b1_sr[b] = iota8_tab[sr_u8[1u << b]];
            omega_tilde[b] = iota8_tab[vref_aes_linear((uint8_t)(1u << b))];
            bf128_t om = omega_tilde[b];
            for (int k = 0; k < 7; k++) om = bf128_sq(om);
            b2_sr[b] = om;
        }
        a5_sr = iota8_tab[sr_u8[0xA5]];

        /* Closed-form absolute trace for GF(2)[x]/(x^128 + x^7 + x^2 + x + 1): Tr(x) = x_121 ^ x_127 */
        auto fast_trace = [](bf128_t x) -> int {
            return (int)(((x.w[3] >> 25) ^ (x.w[3] >> 31)) & 1u);
        };
        uint64_t A[128][2], I[128][2]; memset(A, 0, sizeof(A)); memset(I, 0, sizeof(I));
        for (int i = 0; i < 128; i++) {
            I[i][i >> 6] = 1ULL << (i & 63);
            for (int j = 0; j < 128; j++)
                if (fast_trace(bf128_mul_karatsuba(T.beta[i], T.beta[j]))) A[i][j >> 6] |= 1ULL << (j & 63);
        }
        for (int col = 0; col < 128; col++) {
            int piv = -1;
            for (int row = col; row < 128; row++) if ((A[row][col >> 6] >> (col & 63)) & 1ULL) { piv = row; break; }
            if (piv != col) {
                uint64_t t0=A[col][0],t1=A[col][1]; A[col][0]=A[piv][0]; A[col][1]=A[piv][1]; A[piv][0]=t0; A[piv][1]=t1;
                t0=I[col][0]; t1=I[col][1]; I[col][0]=I[piv][0]; I[col][1]=I[piv][1]; I[piv][0]=t0; I[piv][1]=t1;
            }
            for (int row = 0; row < 128; row++) if (row != col && ((A[row][col >> 6] >> (col & 63)) & 1ULL)) {
                A[row][0]^=A[col][0]; A[row][1]^=A[col][1]; I[row][0]^=I[col][0]; I[row][1]^=I[col][1];
            }
        }
        for (int j = 0; j < 128; j++) {
            bf128_t d = bf128_zero();
            for (int k = 0; k < 128; k++) if ((I[j][k >> 6] >> (k & 63)) & 1ULL) d = bf128_add(d, T.beta[k]);
            beta_dual[j] = d;
        }
        for (int bi = 0; bi < 16; bi++) {
            blimb_byte_tab[bi][0] = bf128_zero();
            for (int v = 1; v < 256; v++) {
                int lsb = __builtin_ctz(v);
                blimb_byte_tab[bi][v] = bf128_add(blimb_byte_tab[bi][v ^ (1 << lsb)], T.b32_ebasis[bi * 8 + lsb]);
            }
        }
        /* Precompute static Frobenius tables for fast wl_mode == 4 verification */
        for (int b = 0; b < 128; b++) {
            bf128_t cur = bf128_zero();
            cur.w[b >> 5] = 1u << (b & 31);
            for (int step = 0; step < 128; step++) {
                cur = bf128_sq(cur);
                sq_bit[step][b] = cur;
            }
        }
        bf256_t u_el = { bf128_zero(), bf128_one() };
        bf256_t su = mithril_fe_sigma_pow(u_el, 129, tau);
        for (int step = 0; step < 128; step++) {
            frob_u_c[step] = su.lo;
            if (step + 1 < 128) su = bf256_sq(su, tau);
        }
        a3b_init_grostl_T();
        a3b_codec = (rank_codec_t *)malloc(sizeof(rank_codec_t));
        rank_codec_init(a3b_codec, MITHRIL_A3B_DEPTH, MITHRIL_A3B_CAP, MITHRIL_A3B_K, MITHRIL_A3B_U, MITHRIL_A3B_RANK_BITS);
    }

    void destroy() { free(a3b_codec); a3b_codec = NULL; rs32_tables_free(&T); }
};

static inline bf256_t fver_inv(bf256_t a, bf128_t tau) {
    bf128_t a0 = a.lo, a1 = a.hi;
    bf128_t norm = bf128_add(bf128_add(bf128_sq(a0), bf128_mul_karatsuba(a0, a1)),
                             bf128_mul_karatsuba(tau, bf128_sq(a1)));
    bf128_t cur = bf128_sq(norm), inv_n = cur;
    for (int i = 2; i < 128; i++) { cur = bf128_sq(cur); inv_n = bf128_mul_karatsuba(inv_n, cur); }
    bf256_t r;
    r.lo = bf128_mul_karatsuba(bf128_add(a0, a1), inv_n);
    r.hi = bf128_mul_karatsuba(a1, inv_n);
    return r;
}

static inline void fver_build_eq_lsb(const bf256_t *z, int n, bf256_t *out, bf128_t tau) {
    out[0] = bf256_one();
    for (int i = 0; i < n; i++) {
        uint32_t half = 1u << i; bf256_t zi = z[i];
        for (int j = (int)half - 1; j >= 0; j--) {
            bf256_t v = out[j], v1 = bf256_mul(v, zi, tau);
            out[j + half] = v1; out[j] = bf256_add(v, v1);
        }
    }
}

static inline void fver_build_c_rs(int rs_mode, const bf256_t gam[7], bf256_t c[128], bf128_t tau) {
    static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
    int ns = (rs_mode == 4) ? 7 : 3;
    const int *gs = (rs_mode == 4) ? g4 : g3;
    c[0] = bf256_one(); int cur_n = 1;
    for (int st = ns - 1; st >= 0; st--) {
        int g = gs[st], b = cur_n; bf256_t gp[16]; gp[0] = bf256_one();
        for (int j = 1; j < g; j++) gp[j] = bf256_mul(gp[j - 1], gam[st], tau);
        for (int j = 1; j < g; j++) {
            bf256_t sig_g[64];
            if (b == 1) sig_g[0] = gp[j];
            else {
                bf256_t cur = mithril_fe_sigma_pow(gp[j], 256 - (b - 1), tau);
                for (int s = 0; s < b; s++) { sig_g[(b - 1) - s] = cur; cur = bf256_sq(cur, tau); }
            }
            for (int k = 0; k < b; k++) c[j * b + k] = bf256_mul(c[k], sig_g[k], tau);
        }
        cur_n *= g;
    }
}

static int rs32_verify_fast_cpu_a3b(
    const rs32_fast_verifier_ctx_t *ctx,
    const uint8_t *wire, size_t wire_len,
    const mithril_protocol_profile_t *prof,
    const mithril_a3b_public_batch_t *pub_batch,
    int *err_code,
    double *pub_prep_ms_out = NULL,
    int n_pub_threads = 1
) {
    if (pub_prep_ms_out) *pub_prep_ms_out = 0.0;
    vref_reader_t r = { wire, wire_len, 0 };
    vref_rs32_hdr_t hdr; uint64_t pow_nonce = 0;
    if (!vref_get(&r, &hdr, sizeof(hdr)) || !vref_get(&r, &pow_nonce, 8)) { *err_code = 101; return 0; }

    uint32_t log_n = 0;
    while (log_n < 30u && (1u << log_n) < hdr.n_hashes) log_n++;
    mithril_canonical_hdr_t chdr; memset(&chdr, 0, sizeof(chdr));
    chdr.wire_version = MITHRIL_WIRE_RS32_V1; chdr.field_bits = 256u; chdr.base_field_bits = 128u;
    chdr.commit_field_bits = 32u; chdr.hash_id = MITHRIL_HASH_BLAKE3_STD; chdr.digest_bytes = 32u;
    chdr.n_hashes = hdr.n_hashes; chdr.log_interleave = hdr.log_interleave;
    chdr.log_k = hdr.log_k; chdr.log_rs = hdr.log_rs; chdr.leaf_bytes = 768u;
    chdr.n_fri_trees = hdr.n_fri_trees;
    chdr.fri_arities[0] = hdr.fri_arity[0]; chdr.fri_arities[1] = hdr.fri_arity[1];
    chdr.fri_arities[2] = hdr.fri_arity[2]; chdr.fri_arities[3] = 1u;
    int r_stop = (log_n == 13u) ? 7 : (log_n == 14u) ? 6 : (log_n == 16u) ? 8 : 10;
    chdr.k_final = hdr.k_final; chdr.n_queries = hdr.n_queries; chdr.pow_bits = hdr.pow_bits;
    chdr.wl_mode = hdr.wl_mode; chdr.rs_mode = hdr.rs_mode;
    if (!mithril_profile_validate_hdr(&chdr, prof, err_code)) return 0;
    if (hdr.wl_mode > 5u || ((hdr.wl_mode == 4u || hdr.wl_mode == 5u) && !pub_batch)) { *err_code = 102; return 0; }

    const bf128_t tau = ctx->tau;
    const int n_queries = (int)hdr.n_queries, pow_bits = (int)hdr.pow_bits;
    const int wl_mode   = (int)hdr.wl_mode,   rs_mode  = (int)hdr.rs_mode;
    const int is_a3     = (wl_mode == 4 || wl_mode == 5);
    const int log_hh    = (int)log_n - 7, log_zc = 13 + log_hh, log_outer = 11 + log_hh;
    const int log_k     = (int)hdr.log_k, log_rs = (int)hdr.log_rs, n_fri_trees = (int)hdr.n_fri_trees;
    const uint32_t k_final = hdr.k_final, n_final = 4u * k_final, n_leaves0 = 1u << (log_rs - 1);

    uint8_t stmt_hash[32]; memset(stmt_hash, 0, sizeof(stmt_hash));
    uint8_t (*a3b_residuals)[128] = NULL;
    double pub_t0 = 0.0;
    auto fver_now_ms = []() -> double {
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
        return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
    };
    if (is_a3) {
        if (pub_prep_ms_out) pub_t0 = fver_now_ms();
        a3b_residuals = (uint8_t (*)[128])malloc((size_t)pub_batch->n_sigs * 128u);
        int vok = (a3b_residuals != NULL) && (wl_mode == 5
            ? mithril_a3d_validate_and_hash_batch_mt(pub_batch, hdr.n_hashes, ctx->a3b_codec, a3b_residuals, stmt_hash, err_code, n_pub_threads)
            : mithril_a3b_validate_and_hash_batch_mt(pub_batch, hdr.n_hashes, ctx->a3b_codec, a3b_residuals, stmt_hash, err_code, n_pub_threads));
        if (!vok) { free(a3b_residuals); return 0; }
        if (pub_prep_ms_out) *pub_prep_ms_out += fver_now_ms() - pub_t0;
    }

    bf256_t zc_q0[32], zc_qinf[32], U_claim[10], bind_s0[7], bind_s2[7], rs_data[128];
    bf256_t wsc_s0[32], wsc_s2[32], t_claim[3], fsc_s0[32], fsc_s2[32];
    uint8_t commit_root[32], fri_roots[4][32];
    bf256_t a_final[512];
    if (!vref_get(&r, zc_q0, (size_t)log_zc * 32u) || !vref_get(&r, zc_qinf, (size_t)log_zc * 32u) ||
        !vref_get(&r, U_claim, 10u * 32u) ||
        (is_a3 && (!vref_get(&r, bind_s0, 7u * 32u) || !vref_get(&r, bind_s2, 7u * 32u))) ||
        !vref_get(&r, rs_data, (size_t)vref_rs_n_scalars(rs_mode) * 32u) ||
        !vref_get(&r, wsc_s0, (size_t)log_outer * 32u) || !vref_get(&r, wsc_s2, (size_t)log_outer * 32u) ||
        !vref_get(&r, t_claim, 3u * 32u) || !vref_get(&r, fsc_s0, (size_t)log_k * 32u) ||
        !vref_get(&r, fsc_s2, (size_t)log_k * 32u) || !vref_get(&r, commit_root, 32u) ||
        !vref_get(&r, fri_roots, (size_t)n_fri_trees * 32u) || !vref_get(&r, a_final, (size_t)k_final * 32u)) {
        free(a3b_residuals); *err_code = 103; return 0;
    }

    mithril_fs_t fs; mithril_fs_init(&fs, "MITHRIL-RS32-V1");
    mithril_fs_absorb(&fs, &hdr, sizeof(hdr));
    mithril_fs_absorb(&fs, commit_root, 32);
    if (is_a3) mithril_fs_absorb(&fs, stmt_hash, 32);

    bf256_t r_zc[32], z_zc[32], alpha_e = bf256_zero();
    for (int k = 0; k < log_zc; k++) r_zc[k] = mithril_fs_squeeze_fe(&fs, 10u + (uint32_t)k);
    bf256_t gamma = mithril_fs_squeeze_fe(&fs, 50), gam[10], gp = bf256_one();
    for (int j = 0; j < 10; j++) { gam[j] = gp; gp = bf256_mul(gp, gamma, tau); }

    bf256_t zc_claim = bf256_zero(), K_carry = bf256_one();
    for (int k = 0; k < log_zc; k++) {
        if (is_a3 && k == 6) alpha_e = mithril_fs_squeeze_fe(&fs, 60);
        bf256_t q_ep = zc_q0[k], qinf = zc_qinf[k];
        int use_alt = vref_eq(r_zc[k], bf256_zero());
        bf256_t q0 = use_alt ? zc_claim : q_ep;
        bf256_t q1 = use_alt ? q_ep
            : bf256_mul(bf256_add(zc_claim, bf256_mul(bf256_add(bf256_one(), r_zc[k]), q0, tau)), fver_inv(r_zc[k], tau), tau);
        if (k == 0 && (!vref_eq(q0, bf256_zero()) || !vref_eq(q1, bf256_zero()))) { free(a3b_residuals); *err_code = 1; return 0; }
        bf256_t msg[2] = { q_ep, qinf }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        if (is_a3 && k >= 6 && k < 13) {
            bf256_t bmsg[2] = { bind_s0[k - 6], bind_s2[k - 6] };
            mithril_fs_absorb(&fs, bmsg, sizeof(bmsg));
        }
        bf256_t z = mithril_fs_squeeze_fe(&fs, 100u + (uint32_t)k); z_zc[k] = z;
        zc_claim = bf256_add(bf256_add(bf256_mul(bf256_add(bf256_one(), z), q0, tau), bf256_mul(z, q1, tau)),
                             bf256_mul(bf256_add(bf256_sq(z, tau), z), qinf, tau));
        if (k >= 13) K_carry = bf256_mul(K_carry, use_alt ? bf256_add(bf256_one(), z) : bf256_mul(z, fver_inv(r_zc[k], tau), tau), tau);
    }
    mithril_fs_absorb(&fs, U_claim, 10u * 32u);

    bf128_t theta = MITHRIL_IOTA16_BASIS[8];
    bf256_t eta = mithril_fs_squeeze_fe(&fs, 200);
    bf256_t kappa_l = (wl_mode != 0) ? mithril_fs_squeeze_fe(&fs, 205) : bf256_zero();
    bf256_t tau_l   = (wl_mode != 0) ? mithril_fs_squeeze_fe(&fs, 206) : bf256_zero();
    bf256_t ep_arr[12], epc = bf256_one();
    for (int i = 0; i < 12; i++) { ep_arr[i] = epc; epc = bf256_mul(epc, eta, tau); }
    bf256_t d_w = ep_arr[10], kap = ep_arr[11], tj[10], tWj[10];
    for (int j = 0; j < 10; j++) { tj[j] = bf256_mul(d_w, gam[j], tau); tWj[j] = bf256_mul(tj[j], K_carry, tau); }

    bf256_t eq_c[64], W_mix[64], W_mix_sr[64];
    fver_build_eq_lsb(z_zc, 6, eq_c, tau);
    static const uint8_t CIRC[8] = { 2, 2, 3, 4, 5, 3, 5, 7 };
    for (int col_src = 0; col_src < 8; col_src++) {
        for (int k = 0; k < 8; k++) {
            int c_src = 8 * col_src + k, col_dst = (col_src - k + 8) & 7;
            bf256_t w1 = bf256_zero(), wsr = bf256_zero();
            for (int i = 0; i < 8; i++) {
                uint8_t mc = CIRC[(k - i + 8) & 7];
                w1  = bf256_add(w1,  bf256_mul_base(eq_c[8 * col_dst + i], ctx->iota8_tab[mc]));
                wsr = bf256_add(wsr, bf256_mul_base(eq_c[8 * col_dst + i], ctx->iota8_tab[ctx->sr_u8[mc]]));
            }
            W_mix[c_src] = w1; W_mix_sr[c_src] = wsr;
        }
    }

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

    bf256_t c_pub = bf256_zero();
    for (int j = 0; j < 10; j++) {
        bf256_t rcp1 = bf256_zero(), rcpsr = bf256_zero();
        for (int col = 0; col < 8; col++) {
            uint8_t rc = (uint8_t)((col << 4) ^ j);
            rcp1  = bf256_add(rcp1,  bf256_mul_base(eq_c[8 * col], ctx->iota8_tab[rc]));
            rcpsr = bf256_add(rcpsr, bf256_mul_base(eq_c[8 * col], ctx->iota8_tab[ctx->sr_u8[rc]]));
        }
        if (j > 0) { rcp1 = bf256_add(rcp1, bf256_from_base(ctx->iota8_tab[0xA5])); rcpsr = bf256_add(rcpsr, bf256_from_base(ctx->a5_sr)); }
        c_pub = bf256_add(c_pub, bf256_mul(ep_arr[j], rcp1, tau));
        c_pub = bf256_add(c_pub, bf256_mul(bf256_mul_base(tWj[j], theta), rcpsr, tau));
    }
    c_pub = bf256_add(c_pub, bf256_mul(kap, bf256_from_base(ctx->iota8_tab[0xA5]), tau));

    bf256_t y_exp = c_pub;
    for (int j = 0; j < 10; j++) y_exp = bf256_add(y_exp, bf256_mul(ep_arr[j], U_claim[j], tau));
    y_exp = bf256_add(y_exp, bf256_mul(ep_arr[10], zc_claim, tau));

    bf256_t eq_lo[128]; fver_build_eq_lsb(z_zc + 6, 7, eq_lo, tau);
    const uint32_t n_hh_v = 1u << log_hh;
    bf256_t *W_a3b[5] = { NULL, NULL, NULL, NULL, NULL };
    if (is_a3) {
        if (pub_prep_ms_out) pub_t0 = fver_now_ms();
        for (int k = 0; k < 5; k++) W_a3b[k] = (bf256_t *)malloc((size_t)n_hh_v * sizeof(bf256_t));
        bf256_t S_pub_auth = bf256_zero();
        if (wl_mode == 5) {
            mithril_a3d_compile_weights_fast_mt(pub_batch, a3b_residuals, hdr.n_hashes, alpha_e, eq_c, ctx->iota8_tab, tau, eq_lo,
                                                W_a3b[0], W_a3b[1], W_a3b[2], W_a3b[3], W_a3b[4], &S_pub_auth, n_pub_threads);
        } else {
            mithril_a3b_compile_weights_fast(pub_batch, a3b_residuals, eq_c, ctx->iota8_tab, alpha_e, tau, eq_lo, hdr.n_hashes,
                                             W_a3b[0], W_a3b[1], W_a3b[2], W_a3b[3], W_a3b[4], &S_pub_auth, n_pub_threads);
        }
        free(a3b_residuals); a3b_residuals = NULL;
        if (pub_prep_ms_out) *pub_prep_ms_out += fver_now_ms() - pub_t0;

        bf256_t bind_claim = S_pub_auth;
        for (int b_rd = 0; b_rd < 7; b_rd++) {
            bf256_t s0b = bind_s0[b_rd], s2b = bind_s2[b_rd], s1b = bf256_add(bind_claim, s0b);
            bf256_t zb  = z_zc[6 + b_rd];
            bind_claim  = bf256_add(bf256_add(bf256_mul(bf256_add(bf256_one(), zb), s0b, tau), bf256_mul(zb, s1b, tau)),
                                    bf256_mul(bf256_add(bf256_sq(zb, tau), zb), s2b, tau));
        }
        y_exp = bf256_add(y_exp, bf256_mul(kappa_l, bind_claim, tau));
    }

    bf256_t wsc_claim = bf256_zero(), M_k[128];
    static const int g4[7] = {2,2,2,2,2,2,2}, g3[3] = {4,4,8};
    int ns = (rs_mode == 4) ? 7 : 3; const int *gs = (rs_mode == 4) ? g4 : g3;
    bf256_t Y = y_exp, gam_st[7]; int cur_n = 128, r_off = 0;
    for (int st = 0; st < ns; st++) {
        int g = gs[st], b = cur_n / g; bf256_t R0 = Y;
        for (int j = 1; j < g; j++) R0 = bf256_add(R0, mithril_fe_sigma_pow(rs_data[r_off + j - 1], j * b, tau));
        mithril_fs_absorb(&fs, &rs_data[r_off], (size_t)(g - 1) * 32u);
        bf256_t gr = mithril_fs_squeeze_fe(&fs, 220u + (uint32_t)st); gam_st[st] = gr;
        bf256_t Yn = R0, gpow = gr;
        for (int j = 1; j < g; j++) { Yn = bf256_add(Yn, bf256_mul(gpow, rs_data[r_off + j - 1], tau)); gpow = bf256_mul(gpow, gr, tau); }
        Y = Yn; r_off += (g - 1); cur_n = b;
    }
    wsc_claim = Y;
    bf256_t c_coeff[128]; fver_build_c_rs(rs_mode, gam_st, c_coeff, tau);
    bf256_t cur_g[128];
    for (int j = 0; j < 128; j++) cur_g[j] = mithril_fe_sigma_pow(eq_lo[j], 129, tau);
    for (int step = 0; step < 128; step++) {
        int k = 127 - step; bf256_t sg = bf256_zero();
        for (int j = 0; j < 128; j++) sg = bf256_add(sg, bf256_mul_base(cur_g[j], ctx->beta_dual[j]));
        M_k[k] = bf256_mul(c_coeff[k], sg, tau);
        if (step + 1 < 128) for (int j = 0; j < 128; j++) cur_g[j] = bf256_sq(cur_g[j], tau);
    }

    bf256_t z_open[32];
    for (int rd = 0; rd < log_outer; rd++) {
        bf256_t s0v = wsc_s0[rd], s2v = wsc_s2[rd], s1v = bf256_add(wsc_claim, s0v);
        bf256_t msg[3] = { s0v, s1v, s2v }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        z_open[rd] = mithril_fs_squeeze_fe(&fs, 300u + (uint32_t)rd); bf256_t z = z_open[rd];
        wsc_claim = bf256_add(s0v, bf256_add(bf256_mul(z, bf256_add(wsc_claim, s2v), tau), bf256_mul(bf256_sq(z, tau), s2v, tau)));
    }

    bf256_t eq_b[8], eq_oc[64], eq_s[4];
    fver_build_eq_lsb(z_open, 3, eq_b, tau); fver_build_eq_lsb(z_open + 3, 6, eq_oc, tau); fver_build_eq_lsb(z_open + 9, 2, eq_s, tau);
    bf256_t f_b1_z[12], f_b1sq_z[12], f_b1sr_z[12], f_m1_z[12], f_b1_r[12], f_b1sr_r[12], f_msr_r[12];
    bf256_t wm1[64], wmsr[64], zc_c[6], zhz_c[16], zhr_c[16], b1[8], b1sq[8], b1sr[8], b2[8], b2sr[8];
    for (int s = 0; s < 12; s++) {
        f_b1_z[s]=mithril_fe_sigma_pow(c_b1_z[s],129,tau); f_b1sq_z[s]=mithril_fe_sigma_pow(c_b1sq_z[s],129,tau);
        f_b1sr_z[s]=mithril_fe_sigma_pow(c_b1sr_z[s],129,tau); f_m1_z[s]=mithril_fe_sigma_pow(c_m1_z[s],129,tau);
        f_b1_r[s]=mithril_fe_sigma_pow(c_b1_r[s],129,tau); f_b1sr_r[s]=mithril_fe_sigma_pow(c_b1sr_r[s],129,tau);
        f_msr_r[s]=mithril_fe_sigma_pow(c_msr_r[s],129,tau);
    }
    for (int c = 0; c < 64; c++) { wm1[c]=mithril_fe_sigma_pow(W_mix[c],129,tau); wmsr[c]=mithril_fe_sigma_pow(W_mix_sr[c],129,tau); }
    for (int j = 0; j < 6; j++) zc_c[j] = mithril_fe_sigma_pow(z_zc[j], 129, tau);
    for (int j = 0; j < log_hh; j++) { zhz_c[j]=mithril_fe_sigma_pow(z_zc[13+j],129,tau); zhr_c[j]=mithril_fe_sigma_pow(r_zc[13+j],129,tau); }
    for (int b = 0; b < 8; b++) {
        b1[b]=mithril_fe_sigma_pow(bf256_from_base(MITHRIL_IOTA16_BASIS[b]),129,tau);
        b1sq[b]=mithril_fe_sigma_pow(bf256_from_base(ctx->b1_sq[b]),129,tau);
        b1sr[b]=mithril_fe_sigma_pow(bf256_from_base(ctx->b1_sr[b]),129,tau);
        b2[b]=mithril_fe_sigma_pow(bf256_from_base(ctx->omega_tilde[b]),129,tau);
        b2sr[b]=mithril_fe_sigma_pow(bf256_from_base(ctx->b2_sr[b]),129,tau);
    }

    const int log_grp = log_hh - 4;
    const uint32_t n_grps = (log_grp >= 0) ? (1u << log_grp) : 0u;
    bf256_t eq_oh_g[256], eq_oh_s[16], eq_grp_c[256], tp_c[15], kap_c = bf256_zero();
    uint8_t pub_mask[15][256];
    bf256_t eq_c_c[64], A_a3b[5][128], kap_a3b = bf256_zero();
    if (is_a3) {
        for (int c = 0; c < 64; c++) eq_c_c[c] = mithril_fe_sigma_pow(eq_c[c], 129, tau);
        kap_a3b = mithril_fe_sigma_pow(kappa_l, 129, tau);
    }
    if (wl_mode >= 1 && wl_mode <= 3) {
        fver_build_eq_lsb(z_open + 11, log_grp, eq_oh_g, tau);
        fver_build_eq_lsb(z_open + 11 + log_grp, 4, eq_oh_s, tau);
        kap_c = mithril_fe_sigma_pow(kappa_l, 129, tau);
        bf256_t tc = bf256_one();
        for (int s = 0; s < 15; s++) { tp_c[s] = mithril_fe_sigma_pow(tc, 129, tau); tc = bf256_mul(tc, tau_l, tau); }
        if (wl_mode >= 2) {
            bf256_t eq_grp[256]; fver_build_eq_lsb(z_zc + 13, log_grp, eq_grp, tau);
            for (uint32_t g = 0; g < n_grps; g++) eq_grp_c[g] = mithril_fe_sigma_pow(eq_grp[g], 129, tau);
            for (uint32_t s = 0; s < 15u; s++)
                for (uint32_t g = 0; g < n_grps; g++) {
                    uint32_t len = 2u + ((g * 7u + 3u) % 15u);
                    int act = (s + 1u < len) ? 1 : 0;
                    int dir = (int)(((g * 13u + s * 5u + 1u) >> 1) & 1u);
                    pub_mask[s][g] = (uint8_t)((wl_mode == 2) ? act : (dir == 0));
                }
        }
    }

    bf256_t E_eval[3] = { bf256_zero(), bf256_zero(), bf256_zero() };
    for (int step = 0; step < 128; step++) {
        bf256_t cf = M_k[127 - step];
        bf256_t eh_z = bf256_one(), eh_r = bf256_one(), C1 = bf256_one(), Cm1 = bf256_zero(), Cmsr = bf256_zero(), G_all = bf256_one();
        for (int j = 0; j < log_hh; j++) {
            bf256_t tz = bf256_add(bf256_one(), bf256_add(zhz_c[j], z_open[11 + j]));
            eh_z = bf256_mul(eh_z, tz, tau);
            if (j < log_grp) G_all = bf256_mul(G_all, tz, tau);
            eh_r = bf256_mul(eh_r, bf256_add(bf256_one(), bf256_add(zhr_c[j], z_open[11 + j])), tau);
        }
        for (int j = 0; j < 6; j++) C1 = bf256_mul(C1, bf256_add(bf256_one(), bf256_add(zc_c[j], z_open[3 + j])), tau);
        for (int c = 0; c < 64; c++) { Cm1 = bf256_add(Cm1, bf256_mul(eq_oc[c], wm1[c], tau)); Cmsr = bf256_add(Cmsr, bf256_mul(eq_oc[c], wmsr[c], tau)); }
        bf256_t B1=bf256_zero(), B1sq=bf256_zero(), B1sr=bf256_zero(), B2=bf256_zero(), B2sr=bf256_zero();
        for (int b = 0; b < 8; b++) {
            B1=bf256_add(B1,bf256_mul(eq_b[b],b1[b],tau)); B1sq=bf256_add(B1sq,bf256_mul(eq_b[b],b1sq[b],tau));
            B1sr=bf256_add(B1sr,bf256_mul(eq_b[b],b1sr[b],tau)); B2=bf256_add(B2,bf256_mul(eq_b[b],b2[b],tau)); B2sr=bf256_add(B2sr,bf256_mul(eq_b[b],b2sr[b],tau));
        }
        bf256_t cz = bf256_mul(cf, eh_z, tau), cr = bf256_mul(cf, eh_r, tau);
        bf256_t BC1_z=bf256_mul(cz,bf256_mul(B1,C1,tau),tau), BC1sq_z=bf256_mul(cz,bf256_mul(B1sq,C1,tau),tau);
        bf256_t BC1sr_z=bf256_mul(cz,bf256_mul(B1sr,C1,tau),tau), BM1_z=bf256_mul(cz,bf256_mul(B2,Cm1,tau),tau);
        bf256_t BC1_r=bf256_mul(cr,bf256_mul(B1,C1,tau),tau), BC1sr_r=bf256_mul(cr,bf256_mul(B1sr,C1,tau),tau), BMsr_r=bf256_mul(cr,bf256_mul(B2sr,Cmsr,tau),tau);
        for (int m = 0; m < 3; m++) {
            bf256_t a1=bf256_zero(),a1q=bf256_zero(),a1s=bf256_zero(),am1=bf256_zero(),r1=bf256_zero(),r1s=bf256_zero(),ams=bf256_zero();
            for (int st = 0; st < 4; st++) {
                int s = 4 * m + st;
                a1=bf256_add(a1,bf256_mul(eq_s[st],f_b1_z[s],tau)); a1q=bf256_add(a1q,bf256_mul(eq_s[st],f_b1sq_z[s],tau));
                a1s=bf256_add(a1s,bf256_mul(eq_s[st],f_b1sr_z[s],tau)); am1=bf256_add(am1,bf256_mul(eq_s[st],f_m1_z[s],tau));
                r1=bf256_add(r1,bf256_mul(eq_s[st],f_b1_r[s],tau)); r1s=bf256_add(r1s,bf256_mul(eq_s[st],f_b1sr_r[s],tau)); ams=bf256_add(ams,bf256_mul(eq_s[st],f_msr_r[s],tau));
            }
            bf256_t acc = bf256_add(bf256_add(bf256_mul(a1,BC1_z,tau),bf256_mul(a1q,BC1sq_z,tau)), bf256_add(bf256_mul(a1s,BC1sr_z,tau),bf256_mul(am1,BM1_z,tau)));
            acc = bf256_add(acc, bf256_add(bf256_mul(ams,BMsr_r,tau), bf256_add(bf256_mul(r1,BC1_r,tau),bf256_mul(r1s,BC1sr_r,tau))));
            E_eval[m] = bf256_add(E_eval[m], acc);
        }
        if (wl_mode >= 1 && wl_mode <= 3) {
            bf256_t elm0 = bf256_zero(), elm1 = bf256_zero(), elo = bf256_zero();
            if (wl_mode == 1) {
                bf256_t sm0=bf256_zero(), so=bf256_zero();
                for (int s = 0; s < 15; s++) { sm0=bf256_add(sm0,bf256_mul(eq_oh_s[s+1],tp_c[s],tau)); so=bf256_add(so,bf256_mul(eq_oh_s[s],tp_c[s],tau)); }
                bf256_t kG = bf256_mul(kap_c, G_all, tau); elm0 = bf256_mul(kG, sm0, tau); elo = bf256_mul(kG, so, tau);
            } else {
                bf256_t vg[256]; for (uint32_t g = 0; g < n_grps; g++) vg[g] = bf256_mul(eq_oh_g[g], eq_grp_c[g], tau);
                bf256_t sm0=bf256_zero(), sm1=bf256_zero(), so=bf256_zero();
                for (int s = 0; s < 15; s++) {
                    bf256_t gm = bf256_zero();
                    for (uint32_t g = 0; g < n_grps; g++) if (pub_mask[s][g]) gm = bf256_add(gm, vg[g]);
                    bf256_t tm_m = bf256_mul(eq_oh_s[s+1], tp_c[s], tau), tm_o = bf256_mul(eq_oh_s[s], tp_c[s], tau);
                    sm0 = bf256_add(sm0, bf256_mul(tm_m, gm, tau));
                    if (wl_mode == 2) so = bf256_add(so, bf256_mul(tm_o, gm, tau));
                    else { sm1 = bf256_add(sm1, bf256_mul(tm_m, bf256_add(G_all, gm), tau)); so = bf256_add(so, tm_o); }
                }
                elm0 = bf256_mul(kap_c, sm0, tau);
                if (wl_mode == 2) elo = bf256_mul(kap_c, so, tau);
                else { elm1 = bf256_mul(kap_c, sm1, tau); elo = bf256_mul(bf256_mul(kap_c, G_all, tau), so, tau); }
                for (uint32_t g = 0; g < n_grps; g++) eq_grp_c[g] = bf256_sq(eq_grp_c[g], tau);
            }
            if (wl_mode == 1 || wl_mode == 2) {
                bf256_t bc = bf256_mul(cf, bf256_mul(B1, C1, tau), tau);
                E_eval[0] = bf256_add(E_eval[0], bf256_mul(bc, bf256_mul(eq_s[0], elm0, tau), tau));
                E_eval[2] = bf256_add(E_eval[2], bf256_mul(bc, bf256_mul(eq_s[3], elo, tau), tau));
            } else {
                bf256_t C5 = bf256_one();
                for (int j = 0; j < 5; j++) C5 = bf256_mul(C5, bf256_add(bf256_one(), bf256_add(zc_c[j], z_open[3 + j])), tau);
                bf256_t zc5_0 = bf256_add(bf256_one(), zc_c[5]);
                bf256_t c_lo = bf256_mul(C5, bf256_mul(zc5_0, bf256_add(bf256_one(), z_open[8]), tau), tau);
                bf256_t c_hi = bf256_mul(C5, bf256_mul(zc5_0, z_open[8], tau), tau);
                bf256_t cfB  = bf256_mul(cf, B1, tau);
                E_eval[0] = bf256_add(E_eval[0], bf256_mul(cfB, bf256_mul(eq_s[0], bf256_add(bf256_mul(elm0, c_lo, tau), bf256_mul(elm1, c_hi, tau)), tau), tau));
                E_eval[2] = bf256_add(E_eval[2], bf256_mul(cfB, bf256_mul(eq_s[3], bf256_mul(elo, c_lo, tau), tau), tau));
            }
            kap_c = bf256_sq(kap_c, tau); for (int s = 0; s < 15; s++) tp_c[s] = bf256_sq(tp_c[s], tau);
        } else if (is_a3) {
            bf256_t cm0 = bf256_zero(), cm1 = bf256_zero(), cp0 = bf256_zero(), cp1 = bf256_zero();
            for (int c = 0; c < 25; c++) {
                cm0 = bf256_add(cm0, bf256_mul(eq_oc[c],      eq_c_c[c], tau));
                cm1 = bf256_add(cm1, bf256_mul(eq_oc[25 + c], eq_c_c[c], tau));
                cp0 = bf256_add(cp0, bf256_mul(eq_oc[25 + c], eq_c_c[25 + c], tau));
            }
            for (int c = 50; c < 64; c++) cp1 = bf256_add(cp1, bf256_mul(eq_oc[c], eq_c_c[c], tau));
            bf256_t cfBk = bf256_mul(bf256_mul(cf, B1, tau), kap_a3b, tau);
            bf256_t cfB0 = bf256_mul(cfBk, eq_s[0], tau);
            bf256_t cfB3 = bf256_mul(cfBk, eq_s[3], tau);
            A_a3b[0][step] = bf256_mul(cfB0, cm0, tau);
            A_a3b[1][step] = bf256_mul(cfB0, cm1, tau);
            A_a3b[2][step] = bf256_mul(cfB0, cp0, tau);
            A_a3b[3][step] = bf256_mul(cfB0, cp1, tau);
            A_a3b[4][step] = bf256_mul(cfB3, cm0, tau);
            for (int c = 0; c < 64; c++) eq_c_c[c] = bf256_sq(eq_c_c[c], tau);
            kap_a3b = bf256_sq(kap_a3b, tau);
        }
        for (int s = 0; s < 12; s++) {
            f_b1_z[s]=bf256_sq(f_b1_z[s],tau); f_b1sq_z[s]=bf256_sq(f_b1sq_z[s],tau); f_b1sr_z[s]=bf256_sq(f_b1sr_z[s],tau); f_m1_z[s]=bf256_sq(f_m1_z[s],tau);
            f_b1_r[s]=bf256_sq(f_b1_r[s],tau); f_b1sr_r[s]=bf256_sq(f_b1sr_r[s],tau); f_msr_r[s]=bf256_sq(f_msr_r[s],tau);
        }
        for (int b = 0; b < 8; b++) { b1[b]=bf256_sq(b1[b],tau); b1sq[b]=bf256_sq(b1sq[b],tau); b1sr[b]=bf256_sq(b1sr[b],tau); b2[b]=bf256_sq(b2[b],tau); b2sr[b]=bf256_sq(b2sr[b],tau); }
        for (int c = 0; c < 64; c++) { wm1[c]=bf256_sq(wm1[c],tau); wmsr[c]=bf256_sq(wmsr[c],tau); }
        for (int j = 0; j < 6; j++) zc_c[j] = bf256_sq(zc_c[j], tau);
        for (int j = 0; j < log_hh; j++) { zhz_c[j]=bf256_sq(zhz_c[j],tau); zhr_c[j]=bf256_sq(zhr_c[j],tau); }
    }
    if (is_a3) {
        /* Phase 3G/3H fast wl_mode == 4/5 Frobenius evaluation:
         *   1. Zero-mul 4-bit nibble bucket reduction: Q_lo[128], Q_hi[128] = XOR_{H: bit_b(W_k[H])=1} eq_oh[H]
         *   2. Precomputed static ctx->sq_bit[step][b] = sigma^{step+1}(x^b) in GF(2^128) + inlined PCLMULQDQ bf256_mul_base!
         *   3. Parallelizes all 5 independent channels when n_pub_threads >= 5! */
        bf256_t *eq_oh = (bf256_t *)malloc((size_t)n_hh_v * sizeof(bf256_t));
        fver_build_eq_lsb(z_open + 11, log_hh, eq_oh, tau);
        bf256_t acc_ch[5];
        auto eval_ch = [&](int k) {
            bf256_t B_nib[64][16];
            bf256_t Q_lo[128], Q_hi[128];
            memset(B_nib, 0, sizeof(B_nib));
            const bf256_t *Wk = W_a3b[k];
            for (uint32_t H = 0; H < n_hh_v; H++) {
                bf256_t eh = eq_oh[H];
                bf256_t wv = Wk[H];
                for (int w = 0; w < 4; w++) {
                    uint32_t vlo = wv.lo.w[w], vhi = wv.hi.w[w];
                    for (int nb = 0; nb < 8; nb++) {
                        uint32_t n0 = (vlo >> (nb * 4)) & 15u;
                        uint32_t n1 = (vhi >> (nb * 4)) & 15u;
                        if (n0) B_nib[w * 8 + nb][n0]      = bf256_add(B_nib[w * 8 + nb][n0], eh);
                        if (n1) B_nib[32 + w * 8 + nb][n1] = bf256_add(B_nib[32 + w * 8 + nb][n1], eh);
                    }
                }
            }
            for (int n = 0; n < 32; n++) {
                bf256_t q0 = bf256_zero(), q1 = bf256_zero(), q2 = bf256_zero(), q3 = bf256_zero();
                bf256_t h0 = bf256_zero(), h1 = bf256_zero(), h2 = bf256_zero(), h3 = bf256_zero();
                for (int v = 1; v < 16; v++) {
                    bf256_t bl = B_nib[n][v], bh = B_nib[32 + n][v];
                    if (v & 1) { q0 = bf256_add(q0, bl); h0 = bf256_add(h0, bh); }
                    if (v & 2) { q1 = bf256_add(q1, bl); h1 = bf256_add(h1, bh); }
                    if (v & 4) { q2 = bf256_add(q2, bl); h2 = bf256_add(h2, bh); }
                    if (v & 8) { q3 = bf256_add(q3, bl); h3 = bf256_add(h3, bh); }
                }
                Q_lo[n * 4 + 0] = q0; Q_lo[n * 4 + 1] = q1; Q_lo[n * 4 + 2] = q2; Q_lo[n * 4 + 3] = q3;
                Q_hi[n * 4 + 0] = h0; Q_hi[n * 4 + 1] = h1; Q_hi[n * 4 + 2] = h2; Q_hi[n * 4 + 3] = h3;
            }
            bf256_t acc_k = bf256_zero();
            for (int step = 0; step < 128; step++) {
                const bf128_t *sq = ctx->sq_bit[step];
                bf256_t t_lo = bf256_zero(), t_hi = bf256_zero();
                for (int b = 0; b < 128; b++) {
                    t_lo = bf256_add(t_lo, bf256_mul_base(Q_lo[b], sq[b]));
                    t_hi = bf256_add(t_hi, bf256_mul_base(Q_hi[b], sq[b]));
                }
                bf256_t u_s = { ctx->frob_u_c[step], bf128_one() };
                bf256_t comb = bf256_add(t_lo, bf256_mul(t_hi, u_s, tau));
                acc_k = bf256_add(acc_k, bf256_mul(A_a3b[k][step], comb, tau));
            }
            acc_ch[k] = acc_k;
        };
        if (n_pub_threads >= 5 && n_hh_v >= 256u) {
            std::thread ch_ths[4];
            for (int k = 1; k < 5; k++) ch_ths[k - 1] = std::thread(eval_ch, k);
            eval_ch(0);
            for (int k = 1; k < 5; k++) ch_ths[k - 1].join();
        } else {
            for (int k = 0; k < 5; k++) eval_ch(k);
        }
        for (int k = 0; k < 4; k++) E_eval[0] = bf256_add(E_eval[0], acc_ch[k]);
        E_eval[2] = bf256_add(E_eval[2], acc_ch[4]);
        free(eq_oh);
        for (int k = 0; k < 5; k++) { free(W_a3b[k]); W_a3b[k] = NULL; }
    }
    bf256_t wsc_rhs = bf256_zero();
    for (int m = 0; m < 3; m++) wsc_rhs = bf256_add(wsc_rhs, bf256_mul(t_claim[m], E_eval[m], tau));
    if (!vref_eq(wsc_claim, wsc_rhs)) { *err_code = 5; return 0; }
    mithril_fs_absorb(&fs, t_claim, 3u * 32u);

    int fri_commit_round[4], fri_tree_depth[4];
    {
        int cur_rd = 1;
        for (int fr = 0; fr < n_fri_trees; fr++) {
            int a = (int)chdr.fri_arities[fr], log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1;
            fri_commit_round[fr] = cur_rd; fri_tree_depth[fr] = log_rs - cur_rd - log_a; cur_rd += log_a;
        }
    }

    bf256_t lam_f = mithril_fs_squeeze_fe(&fs, 400), lam2_f = bf256_sq(lam_f, tau);
    bf256_t fsc_claim = bf256_add(t_claim[0], bf256_add(bf256_mul(lam_f, t_claim[1], tau), bf256_mul(lam2_f, t_claim[2], tau)));
    bf256_t z_fri[32]; int fri_r = 0;
    for (int i = 0; i < log_k; i++) {
        if (i < r_stop && fri_r < n_fri_trees && i == fri_commit_round[fri_r]) { mithril_fs_absorb(&fs, fri_roots[fri_r], 32); fri_r++; }
        bf256_t s0v = fsc_s0[i], s2v = fsc_s2[i], s1v = bf256_add(fsc_claim, s0v);
        bf256_t msg[3] = { s0v, s1v, s2v }; mithril_fs_absorb(&fs, msg, sizeof(msg));
        z_fri[i] = mithril_fs_squeeze_fe(&fs, 500u + (uint32_t)i); bf256_t z = z_fri[i];
        fsc_claim = bf256_add(s0v, bf256_add(bf256_mul(z, bf256_add(fsc_claim, s2v), tau), bf256_mul(bf256_sq(z, tau), s2v, tau)));
        if (i + 1 == r_stop) mithril_fs_absorb(&fs, a_final, (size_t)k_final * 32u);
    }

    bf256_t eq_col_eval = bf256_one();
    for (int i = 0; i < log_k; i++) eq_col_eval = bf256_mul(eq_col_eval, bf256_add(bf256_one(), bf256_add(z_open[3 + i], z_fri[i])), tau);
    bf256_t eq_tail[512]; fver_build_eq_lsb(z_fri + r_stop, log_k - r_stop, eq_tail, tau);
    bf256_t c_star = bf256_zero();
    for (uint32_t k = 0; k < k_final; k++) c_star = bf256_add(c_star, bf256_mul(a_final[k], eq_tail[k], tau));
    if (!vref_eq(fsc_claim, bf256_mul(c_star, eq_col_eval, tau))) { *err_code = 8; return 0; }

    auto get_tw_e = [&](int stage_i, uint32_t pair_idx) -> bf128_t {
        bf128_t acc = bf128_zero();
        for (int m_bit = stage_i + 1; m_bit < log_rs; m_bit++)
            if ((pair_idx >> (m_bit - stage_i - 1)) & 1u) acc = bf128_add(acc, ctx->T.wb_e[stage_i][m_bit]);
        return acc;
    };

    bf256_t F_final[2048];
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
                    bf256_t a = bf256_add(u, bf256_mul_base(v, tw));
                    F[blk + j] = a; F[blk + j + half] = bf256_add(a, v);
                }
            }
        }
    }

    if (pow_bits > 0) {
        uint8_t blk[64]; memset(blk, 0, 64);
        memcpy(blk, fs.st, 32); memcpy(blk + 32, &pow_nonce, 8); blk[40] = 0x80u;
        uint8_t p[64]; mithril_grostl_p512_rounds(blk, NULL, NULL, p);
        uint8_t dig[8]; for (int i = 0; i < 8; i++) dig[i] = p[i] ^ blk[i];
        uint64_t h0 = 0; memcpy(&h0, dig, 8);
        uint64_t mask = (pow_bits >= 64) ? ~0ULL : ((1ULL << pow_bits) - 1ULL);
        if ((h0 & mask) != 0ULL) { *err_code = 9; return 0; }
        mithril_fs_absorb(&fs, &pow_nonce, sizeof(uint64_t));
    }

    uint32_t raw_q[256], u0[256];
    for (int qi = 0; qi < n_queries; qi++) raw_q[qi] = mithril_fs_squeeze_u32(&fs, 1000u + (uint32_t)qi) & (n_leaves0 - 1u);
    uint32_t nu0 = vref_dedup_sort(raw_q, n_queries, u0);

    bf256_t eq_row[8]; fver_build_eq_lsb(z_open, 3, eq_row, tau);
    bf256_t lw[3] = { bf256_one(), lam_f, lam2_f };
    uint8_t l0_digs[256][32];
    bf256_t cur_vals[256];
    auto fold_fast = [&](bf256_t f0, bf256_t f1, int ri, uint32_t pair_idx, bf256_t z) -> bf256_t {
        bf128_t tw = get_tw_e(ri, pair_idx);
        bf256_t d = bf256_add(f0, f1), e = bf256_add(f0, bf256_mul_base(d, tw));
        return bf256_add(e, bf256_mul(z, bf256_add(e, d), tau));
    };

    if (r.pos + (size_t)nu0 * 768u > r.len) { *err_code = 107; return 0; }
    const uint8_t *leaf_base = r.buf + r.pos;
    r.pos += (size_t)nu0 * 768u;

    auto eval_leaves = [&](uint32_t i_beg, uint32_t i_end) {
        for (uint32_t i = i_beg; i < i_end; i++) {
            const uint8_t *leaf = leaf_base + (size_t)i * 768u;
            mithril_b3_hash_768(leaf, l0_digs[i]);
            bf256_t f0_pt[2] = { bf256_zero(), bf256_zero() };
            for (int p = 0; p < 3; p++) {
                for (int s = 0; s < 2; s++) {
                    const uint8_t *blk = leaf + (p * 2 + s) * 128;
                    bf256_t pv = bf256_zero();
                    for (int l = 0; l < 8; l++) {
                        bf128_t e = bf128_zero();
                        for (int k = 0; k < 4; k++) {
                            e = bf128_add(e, ctx->blimb_byte_tab[ 0 + k][blk[ 0 + 4*l + k]]);
                            e = bf128_add(e, ctx->blimb_byte_tab[ 4 + k][blk[32 + 4*l + k]]);
                            e = bf128_add(e, ctx->blimb_byte_tab[ 8 + k][blk[64 + 4*l + k]]);
                            e = bf128_add(e, ctx->blimb_byte_tab[12 + k][blk[96 + 4*l + k]]);
                        }
                        pv = bf256_add(pv, bf256_mul_base(eq_row[l], e));
                    }
                    f0_pt[s] = bf256_add(f0_pt[s], bf256_mul(lw[p], pv, tau));
                }
            }
            cur_vals[i] = fold_fast(f0_pt[0], f0_pt[1], 0, u0[i], z_fri[0]);
        }
    };
    if (n_pub_threads >= 2 && nu0 >= 32u) {
        int lt = (n_pub_threads > 8) ? 8 : n_pub_threads;
        std::thread lths[7];
        for (int t = 1; t < lt; t++) {
            uint32_t b = (nu0 * (uint32_t)t) / (uint32_t)lt;
            uint32_t e = (nu0 * (uint32_t)(t + 1)) / (uint32_t)lt;
            lths[t - 1] = std::thread(eval_leaves, b, e);
        }
        eval_leaves(0u, nu0 / (uint32_t)lt);
        for (int t = 1; t < lt; t++) lths[t - 1].join();
    } else {
        eval_leaves(0u, nu0);
    }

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
                if (paired) memcpy(sdig, cur_d[i + 1], 32);
                else if (!vref_get(&r, sdig, 32)) { *err_code = 108; return 0; }
                if ((idx & 1u) == 0u) mithril_b3_hash_parent(cur_d[i], sdig, nxt_d[nn]);
                else                  mithril_b3_hash_parent(sdig, cur_d[i], nxt_d[nn]);
                nxt_i[nn++] = idx >> 1; i += paired ? 2u : 1u;
            }
            memcpy(cur_i, nxt_i, (size_t)nn * sizeof(uint32_t));
            memcpy(cur_d, nxt_d, (size_t)nn * 32u); nc = nn;
        }
        if (nc != 1 || memcmp(cur_d[0], commit_root, 32) != 0) { *err_code = 10; return 0; }
    }

    uint32_t prev_pos[256], n_prev = nu0;
    memcpy(prev_pos, u0, (size_t)n_prev * sizeof(uint32_t));
    for (int fr = 0; fr < n_fri_trees; fr++) {
        int a = (int)chdr.fri_arities[fr], log_a = (a == 8) ? 3 : (a == 4) ? 2 : 1, f_rd0 = fri_commit_round[fr];
        uint32_t grp_raw[256], grp_u[256];
        for (uint32_t i = 0; i < n_prev; i++) grp_raw[i] = prev_pos[i] >> log_a;
        uint32_t ng = vref_dedup_sort(grp_raw, (int)n_prev, grp_u);
        uint8_t f_digs[256][32]; bf256_t nxt_vals[256];
        for (uint32_t gi = 0; gi < ng; gi++) {
            uint32_t g = grp_u[gi]; bf256_t leaf[8]; uint8_t known = 0;
            for (uint32_t i = 0; i < n_prev; i++) if ((prev_pos[i] >> log_a) == g) {
                leaf[prev_pos[i] & (uint32_t)(a - 1)] = cur_vals[i]; known |= (uint8_t)(1u << (prev_pos[i] & (uint32_t)(a - 1)));
            }
            for (int s = 0; s < a; s++) if (!((known >> s) & 1u)) if (!vref_get(&r, &leaf[s], 32u)) { *err_code = 109; return 0; }
            mithril_b3_hash_fri_group(leaf, a, f_digs[gi]);
            bf256_t tmp[8]; memcpy(tmp, leaf, (size_t)a * sizeof(bf256_t));
            int cur_a = a;
            for (int step = 0; step < log_a; step++) {
                int half = cur_a >> 1;
                for (int k = 0; k < half; k++)
                    tmp[k] = fold_fast(tmp[2*k], tmp[2*k + 1], f_rd0 + step, (g * (uint32_t)half) + (uint32_t)k, z_fri[f_rd0 + step]);
                cur_a = half;
            }
            nxt_vals[gi] = tmp[0];
        }
        uint32_t cur_i[256], nxt_i[256], nc = ng; uint8_t cur_d[256][32], nxt_d[256][32];
        memcpy(cur_i, grp_u, (size_t)nc * sizeof(uint32_t)); memcpy(cur_d, f_digs, (size_t)nc * 32u);
        for (int d = 0; d < fri_tree_depth[fr]; d++) {
            uint32_t nn = 0;
            for (uint32_t i = 0; i < nc; ) {
                uint32_t idx = cur_i[i], sib = idx ^ 1u; uint8_t sdig[32];
                int paired = (i + 1 < nc && cur_i[i + 1] == sib);
                if (paired) memcpy(sdig, cur_d[i + 1], 32);
                else if (!vref_get(&r, sdig, 32)) { *err_code = 110; return 0; }
                if ((idx & 1u) == 0u) mithril_b3_hash_parent(cur_d[i], sdig, nxt_d[nn]);
                else                  mithril_b3_hash_parent(sdig, cur_d[i], nxt_d[nn]);
                nxt_i[nn++] = idx >> 1; i += paired ? 2u : 1u;
            }
            memcpy(cur_i, nxt_i, (size_t)nn * sizeof(uint32_t)); memcpy(cur_d, nxt_d, (size_t)nn * 32u); nc = nn;
        }
        if (nc != 1 || memcmp(cur_d[0], fri_roots[fr], 32) != 0) { *err_code = 11 + fr; return 0; }
        memcpy(prev_pos, grp_u, (size_t)ng * sizeof(uint32_t)); n_prev = ng;
        memcpy(cur_vals, nxt_vals, (size_t)ng * sizeof(bf256_t));
    }
    for (uint32_t i = 0; i < n_prev; i++) if (!vref_eq(cur_vals[i], F_final[prev_pos[i]])) { *err_code = 20; return 0; }
    if (r.pos != wire_len) { *err_code = 111; return 0; }
    *err_code = 0;
    return 1;
}

static inline int rs32_verify_fast_cpu(
    const rs32_fast_verifier_ctx_t *ctx,
    const uint8_t *wire, size_t wire_len,
    const mithril_protocol_profile_t *prof,
    int *err_code
) {
    return rs32_verify_fast_cpu_a3b(ctx, wire, wire_len, prof, NULL, err_code, NULL);
}

#endif /* MITHRIL_RS32_VERIFIER_FAST_CUH */
