/*
 * Mithril RotWOTS-128 — Optimized Native Verifier Benchmark
 * Governing Baseline: 29 chains, cap=25, R=302, 498-byte explicit-randomizer authorization
 *
 * Benchmarks per-stage breakdown (challenge+unrank, chains, pk_root) and full verification
 * in verifications/core/sec (isolated 1-core & batched 1-core) across AVX2 / AVX-512 / SHA-NI.
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <openssl/sha.h>
#include "rotwots_fast.hpp"

using namespace mithril_rotwots_sha256;
using namespace mithril_fast;
using Clock = std::chrono::steady_clock;

static double ns_since(Clock::time_point t0) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
}

struct FastProfile {
    const char *name;
    int L, cap, R;
    bool explicit_salt;
    int auth_bytes;
};

struct FastLaneState {
    uint8_t  account_pk[32];
    uint32_t lane_id;
    uint32_t rec_epoch;
    uint64_t gen;
    uint32_t pk_root[4];
};

struct FastSig {
    uint64_t gen;
    uint64_t expiry_slot;
    uint32_t next_pk[4];
    uint32_t salt[4];
    uint32_t chains[32][4];
    uint8_t  msg[32];
};

static inline __uint128_t load_u128_be(const uint8_t b[16]) {
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 8; i++) hi = (hi << 8) | b[i];
    for (int i = 0; i < 8; i++) lo = (lo << 8) | b[8 + i];
    return (((__uint128_t)hi) << 64) | lo;
}

static inline void compute_challenge_and_unrank(
    const FastProfile &p, const FastCsDecoder &dec,
    const FastLaneState &st, const FastSig &sig,
    uint8_t digits_out[32]
) {
    uint8_t buf[192];
    build_context_block(0x4D544D31u, 1u, st.account_pk, st.lane_id, st.rec_epoch, st.gen, buf);
    size_t off = 64;
    for (int k = 0; k < 4; k++) { store_be32(buf + off, st.pk_root[k]); off += 4; }
    for (int k = 0; k < 4; k++) { store_be32(buf + off, sig.next_pk[k]); off += 4; }
    if (p.explicit_salt) {
        for (int k = 0; k < 4; k++) { store_be32(buf + off, sig.salt[k]); off += 4; }
    }
    store_be32(buf + off, (uint32_t)(sig.expiry_slot >> 32)); off += 4;
    store_be32(buf + off, (uint32_t)(sig.expiry_slot & 0xFFFFFFFFu)); off += 4;
    std::memcpy(buf + off, sig.msg, 32); off += 32;

    uint8_t dig[32];
    hash_bytes_fast(buf, off, dig);
    dec.unrank(load_u128_be(dig), digits_out);
}

static void keygen_fast(const FastProfile &p, const uint8_t acct[32], uint32_t lane, uint32_t ep, uint64_t gen,
                        uint32_t sk_out[32][4], uint32_t pk_out[4]) {
    uint8_t ctx[64];
    build_context_block(0x4D544831u, 1u, acct, lane, ep, gen, ctx);
    uint32_t iv_g[8];
    precompute_iv_g(ctx, iv_g);
    ChainJob128 jobs[32];
    for (int i = 0; i < p.L; i++) {
        uint32_t w[16] = {0};
        w[0] = 0x534B0000u | (uint32_t)i;
        w[5] = 0x80000000u; w[15] = STEP_MSG_BITS;
        uint32_t out[8];
        compress_1block_iv_scalar(iv_g, w, out);
        for (int k = 0; k < 4; k++) { sk_out[i][k] = out[k]; jobs[i].node_w[k] = out[k]; }
        jobs[i].iv_g = iv_g; jobs[i].chain_hi = (uint32_t)i << 16;
        jobs[i].cur_step = 0; jobs[i].rem_steps = (uint32_t)p.cap; jobs[i].orig_idx = (uint32_t)i;
    }
    eval_chains_iv_dispatch(jobs, p.L);
    uint32_t ep_arr[32][4];
    for (int i = 0; i < p.L; i++) {
        int idx = (int)jobs[i].orig_idx;
        for (int k = 0; k < 4; k++) ep_arr[idx][k] = jobs[i].node_w[k];
    }
    hash_root_from_iv_g(iv_g, ep_arr, p.L, pk_out);
}

static void bench_fast_profile(const FastProfile &p) {
    FastCsDecoder dec(p.L, p.cap, p.R);
    if (!dec.capacity_ok) {
        std::fprintf(stderr, "FATAL: %s has < 128-bit capacity!\n", p.name);
        std::exit(1);
    }

    uint8_t acct[32]; for (int i = 0; i < 32; i++) acct[i] = (uint8_t)(i * 7 + 1);
    uint32_t sk0[32][4], sk1[32][4], pk0[4], pk1[4];
    keygen_fast(p, acct, 0, 0, 0, sk0, pk0);
    keygen_fast(p, acct, 0, 0, 1, sk1, pk1);

    FastLaneState st0{};
    std::memcpy(st0.account_pk, acct, 32);
    st0.lane_id = 0; st0.rec_epoch = 0; st0.gen = 0;
    for (int k = 0; k < 4; k++) st0.pk_root[k] = pk0[k];

    FastSig sig{};
    sig.gen = 0; sig.expiry_slot = 5000;
    for (int k = 0; k < 4; k++) { sig.next_pk[k] = pk1[k]; sig.salt[k] = 0xCAFE0000u + k; }
    for (int i = 0; i < 32; i++) sig.msg[i] = (uint8_t)(i * 19 + 3);

    /* Sign once + validate exact sum and cap */
    uint8_t digits_check[32];
    compute_challenge_and_unrank(p, dec, st0, sig, digits_check);
    int sum_chk = 0;
    for (int i = 0; i < p.L; i++) {
        if (digits_check[i] > p.cap) { std::fprintf(stderr, "FATAL: digit > cap!\n"); std::exit(1); }
        sum_chk += digits_check[i];
    }
    if (sum_chk != p.R) { std::fprintf(stderr, "FATAL: sum %d != R %d!\n", sum_chk, p.R); std::exit(1); }

    uint8_t ctx0[64]; build_context_block(0x4D544831u, 1u, acct, 0, 0, 0, ctx0);
    uint32_t iv0[8]; precompute_iv_g(ctx0, iv0);
    ChainJob128 sjobs[32];
    for (int i = 0; i < p.L; i++) {
        sjobs[i].iv_g = iv0; sjobs[i].chain_hi = (uint32_t)i << 16;
        sjobs[i].cur_step = 0; sjobs[i].rem_steps = (uint32_t)(p.cap - digits_check[i]);
        for (int k = 0; k < 4; k++) sjobs[i].node_w[k] = sk0[i][k];
        sjobs[i].orig_idx = (uint32_t)i;
    }
    eval_chains_iv_dispatch(sjobs, p.L);
    for (int i = 0; i < p.L; i++) {
        int idx = (int)sjobs[i].orig_idx;
        for (int k = 0; k < 4; k++) sig.chains[idx][k] = sjobs[i].node_w[k];
    }

    /* Isolated verify (uses in-register masked AVX-512 when AVX-512 active!) */
    auto verify_iso = [&](const FastLaneState &st, const FastSig &s) -> bool {
        if (s.gen != st.gen) return false;
        uint8_t digits[32];
        compute_challenge_and_unrank(p, dec, st, s, digits);
        uint8_t ctx[64];
        build_context_block(0x4D544831u, 1u, st.account_pk, st.lane_id, st.rec_epoch, st.gen, ctx);
        uint32_t iv_g[8];
        precompute_iv_g(ctx, iv_g);

        uint32_t ep_arr[32][4];
#ifdef __AVX512F__
        if (g_active_backend == SimdBackend::AVX512) {
            eval_single_sig_avx512(iv_g, p.L, p.cap, digits, s.chains, ep_arr);
        } else
#endif
        {
            ChainJob128 jobs[32];
            for (int i = 0; i < p.L; i++) {
                jobs[i].iv_g = iv_g; jobs[i].chain_hi = (uint32_t)i << 16;
                jobs[i].cur_step = (uint32_t)(p.cap - digits[i]);
                jobs[i].rem_steps = (uint32_t)digits[i];
                for (int k = 0; k < 4; k++) jobs[i].node_w[k] = s.chains[i][k];
                jobs[i].orig_idx = (uint32_t)i;
            }
            eval_chains_iv_dispatch(jobs, p.L);
            for (int i = 0; i < p.L; i++) {
                int idx = (int)jobs[i].orig_idx;
                for (int k = 0; k < 4; k++) ep_arr[idx][k] = jobs[i].node_w[k];
            }
        }
        uint32_t root[4];
        hash_root_from_iv_g(iv_g, ep_arr, p.L, root);
        return (root[0] == st.pk_root[0] && root[1] == st.pk_root[1] &&
                root[2] == st.pk_root[2] && root[3] == st.pk_root[3]);
    };

    if (!verify_iso(st0, sig)) { std::fprintf(stderr, "FATAL: %s valid sig rejected!\n", p.name); std::exit(1); }
    FastSig bad = sig; bad.msg[0] ^= 1;
    if (verify_iso(st0, bad)) { std::fprintf(stderr, "FATAL: %s tamper msg accepted!\n", p.name); std::exit(1); }

    /* Measure isolated 1-core p50 & throughput + per-stage breakdown */
    const int N_ISO = 1000;
    std::vector<double> iso_us(N_ISO);
    auto ti0 = Clock::now();
    for (int i = 0; i < N_ISO; i++) {
        auto t0 = Clock::now();
        if (!verify_iso(st0, sig)) std::exit(1);
        iso_us[i] = ns_since(t0) / 1000.0;
    }
    double iso_total_s = ns_since(ti0) / 1e9;
    std::sort(iso_us.begin(), iso_us.end());

    /* Per-stage breakdown (challenge+unrank vs chains vs pk_root) */
    auto ts0 = Clock::now();
    uint8_t d_tmp[32];
    for (int i = 0; i < 1000; i++) compute_challenge_and_unrank(p, dec, st0, sig, d_tmp);
    double st_unrank_us = ns_since(ts0) / 1e6;

    auto ts1 = Clock::now();
    uint32_t root_tmp[4], ep_tmp[32][4] = {{0}};
    for (int i = 0; i < 1000; i++) hash_root_from_iv_g(iv0, ep_tmp, p.L, root_tmp);
    double st_root_us = ns_since(ts1) / 1e6;

    /* Batched 1-core throughput (B=64, zero per-batch malloc, O(N) counting sort, SIMD batched pk_root!) */
    constexpr int B = 64;
    std::vector<ChainJob128> jobs((size_t)B * p.L);
    std::vector<ChainJob128> sorted_jobs((size_t)B * p.L);
    std::vector<std::array<uint32_t, 8>> ivs(B);
    std::vector<std::array<std::array<uint32_t, 4>, 32>> all_eps(B);
    const int NB = 80;

    auto tb0 = Clock::now();
    for (int b = 0; b < NB; b++) {
        int jn = 0;
        int bucket_cnt[65] = {0};
        for (int s = 0; s < B; s++) {
            uint8_t digits[32];
            compute_challenge_and_unrank(p, dec, st0, sig, digits);
            uint8_t ctx[64];
            build_context_block(0x4D544831u, 1u, st0.account_pk, st0.lane_id, st0.rec_epoch, st0.gen, ctx);
            precompute_iv_g(ctx, ivs[s].data());
            for (int i = 0; i < p.L; i++) {
                uint8_t d = digits[i];
                if (d == 0) {
                    for (int k = 0; k < 4; k++) all_eps[s][i][k] = sig.chains[i][k];
                } else {
                    ChainJob128 &jb = jobs[jn++];
                    jb.iv_g = ivs[s].data();
                    jb.chain_hi = (uint32_t)i << 16;
                    jb.cur_step = (uint32_t)(p.cap - d);
                    jb.rem_steps = (uint32_t)d;
                    for (int k = 0; k < 4; k++) jb.node_w[k] = sig.chains[i][k];
                    jb.orig_idx = (uint32_t)(s * p.L + i);
                    bucket_cnt[d]++;
                }
            }
        }
        /* O(N) counting sort descending by rem_steps! */
        int pos[65]; int acc = 0;
        for (int d = p.cap; d >= 1; d--) { pos[d] = acc; acc += bucket_cnt[d]; }
        for (int j = 0; j < jn; j++) sorted_jobs[pos[jobs[j].rem_steps]++] = jobs[j];

        eval_chains_iv_dispatch(sorted_jobs.data(), jn);

        for (int j = 0; j < jn; j++) {
            uint32_t o = sorted_jobs[j].orig_idx;
            int s = (int)(o / (uint32_t)p.L);
            int i = (int)(o % (uint32_t)p.L);
            for (int k = 0; k < 4; k++) all_eps[s][i][k] = sorted_jobs[j].node_w[k];
        }

        /* SIMD batched pk_root hashing (16-way AVX-512 or 8-way AVX2)! */
#ifdef __AVX512F__
        if (g_active_backend == SimdBackend::AVX512) {
            for (int s = 0; s < B; s += 16) {
                uint32_t iv16[16][8];
                const uint32_t (*ep16[16])[4];
                for (int l = 0; l < 16; l++) {
                    std::memcpy(iv16[l], ivs[s + l].data(), 32);
                    ep16[l] = reinterpret_cast<const uint32_t (*)[4]>(all_eps[s + l].data());
                }
                uint32_t r16[16][4];
                hash_roots_x16_avx512(iv16, ep16, p.L, r16);
                for (int l = 0; l < 16; l++) if (r16[l][0] != st0.pk_root[0]) std::exit(1);
            }
        } else
#endif
#ifdef __AVX2__
        if (g_active_backend == SimdBackend::AVX2) {
            for (int s = 0; s < B; s += 8) {
                uint32_t iv8[8][8];
                const uint32_t (*ep8[8])[4];
                for (int l = 0; l < 8; l++) {
                    std::memcpy(iv8[l], ivs[s + l].data(), 32);
                    ep8[l] = reinterpret_cast<const uint32_t (*)[4]>(all_eps[s + l].data());
                }
                uint32_t r8[8][4];
                hash_roots_x8_avx2(iv8, ep8, p.L, r8);
                for (int l = 0; l < 8; l++) if (r8[l][0] != st0.pk_root[0]) std::exit(1);
            }
        } else
#endif
        {
            for (int s = 0; s < B; s++) {
                uint32_t r[4];
                hash_root_from_iv_g(ivs[s].data(), reinterpret_cast<const uint32_t (*)[4]>(all_eps[s].data()), p.L, r);
                if (r[0] != st0.pk_root[0]) std::exit(1);
            }
        }
    }
    double batch_s = ns_since(tb0) / 1e9;

    std::printf("| %-26s | %3d B | %5.2fus | %4.2fus | %4.2fus | %10.0f /c/s | %10.0f /c/s |\n",
                p.name, p.auth_bytes, iso_us[N_ISO / 2], st_unrank_us, st_root_us,
                N_ISO / iso_total_s, (NB * (double)B) / batch_s);
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--backend=shani") == 0)       g_active_backend = SimdBackend::SHANI;
        else if (std::strcmp(argv[i], "--backend=avx512") == 0) g_active_backend = SimdBackend::AVX512;
        else if (std::strcmp(argv[i], "--backend=avx2") == 0)   g_active_backend = SimdBackend::AVX2;
        else if (std::strcmp(argv[i], "--backend=scalar") == 0) g_active_backend = SimdBackend::SCALAR;
    }
    std::printf("=== Mithril RotWOTS-128 FAST Verifier (u128 Grouped Unrank + CountingSort + InReg AVX-512 + SIMD Root) ===\n");
    std::printf("Active backend: %s\n\n", backend_name(g_active_backend));
    std::printf("| %-26s | %5s | %7s | %6s | %6s | %15s | %15s |\n",
                "Profile", "Auth", "Iso p50", "Unrank", "Root", "Iso 1-core", "Batch 1-core");
    std::printf("|----------------------------|-------|---------|--------|--------|-----------------|-----------------|\n");

    bench_fast_profile({"Baseline 29/25/302 ExpSalt", 29, 25, 302, true,  498});
    bench_fast_profile({"Fast-Cap28 29/28/277 Imp",   29, 28, 277, false, 486});
    bench_fast_profile({"Fast-Cap28 28/28/334 Exp",   28, 28, 334, true,  486});
    bench_fast_profile({"PerfCtrl   30/28/245 Exp",   30, 28, 245, true,  502});

    std::printf("\nALL OPTIMIZED ROTWOTS-128 VERIFICATION GATES PASSED!\n");
    return 0;
}
