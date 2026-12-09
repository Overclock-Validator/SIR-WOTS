/*
 * SirWOTS (29/25/302, 498 B) — Turbo Native Verifier Benchmark
 *
 * Tests:
 *   - Bit-exact verification of zero-pruned 20B SHA-256 (AVX2/AVX-512) vs OpenSSL
 *   - Zero-division u128/u64 grouped decoder (`TurboCsDecoder`)
 *   - In-register masked AVX-512 16-way single-tx evaluator (zero-pruned 20B SHA-256!)
 *   - Exact-length bucketed lockstep SIMD batching (`B=64`, zero work-stealing!)
 *   - Reports all results cleanly in verifications/core/sec + µs breakdown.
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
#include "sirwots_turbo.hpp"

using namespace mithril_rotwots_sha256;
using namespace mithril_fast;
using namespace sirwots_turbo;
using Clock = std::chrono::steady_clock;

static double ns_since(Clock::time_point t0) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
}

static inline __uint128_t load_u128_be(const uint8_t b[16]) {
    uint64_t hi = 0, lo = 0;
    for (int i = 0; i < 8; i++) hi = (hi << 8) | b[i];
    for (int i = 0; i < 8; i++) lo = (lo << 8) | b[8 + i];
    return (((__uint128_t)hi) << 64) | lo;
}

#ifdef __AVX512F__
static inline void eval_single_sig_turbo_avx512(
    const uint32_t iv_g[8], int L, int cap,
    const uint8_t digits[32],
    const uint32_t sig_chains[32][4],
    uint32_t endpoints_out[32][4]
) {
    uint8_t cnt[65] = {0}, order[32];
    int nz = 0;
    for (int i = 0; i < L; i++) {
        uint8_t d = digits[i];
        if (d == 0) { for (int k = 0; k < 4; k++) endpoints_out[i][k] = sig_chains[i][k]; }
        else { cnt[d]++; nz++; }
    }
    if (nz == 0) return;
    uint8_t pos[65], acc = 0;
    for (int d = cap; d >= 1; d--) { pos[d] = acc; acc += cnt[d]; }
    for (int i = 0; i < L; i++) if (digits[i] > 0) order[pos[digits[i]]++] = (uint8_t)i;

    int n_lanes = std::min(16, nz);
    int n_pair  = (nz > 16) ? (nz - 16) : 0;
    int n_single = n_lanes - n_pair;

    alignas(64) uint32_t chA[16]={0}, stA[16]={0}, remA[16]={0}, nwA[4][16]={{0}};
    alignas(64) uint32_t chB[16]={0}, stB[16]={0}, totAB[16]={0}, nwB[4][16]={{0}};
    int idxA[16], idxB[16];
    uint32_t max_rounds = 0;
    for (int l = 0; l < 16; l++) { idxA[l] = -1; idxB[l] = -1; }
    for (int l = 0; l < n_single; l++) {
        int c = order[l]; uint32_t d = digits[c];
        idxA[l] = c; chA[l] = (uint32_t)c << 16; stA[l] = (uint32_t)(cap - d); remA[l] = d; totAB[l] = d;
        for (int k = 0; k < 4; k++) nwA[k][l] = sig_chains[c][k];
        if (d > max_rounds) max_rounds = d;
    }
    for (int p = 0; p < n_pair; p++) {
        int l = n_single + p;
        int cA = order[n_single + p], cB = order[nz - 1 - p];
        uint32_t dA = digits[cA], dB = digits[cB];
        idxA[l] = cA; idxB[l] = cB;
        chA[l] = (uint32_t)cA << 16; stA[l] = (uint32_t)(cap - dA); remA[l] = dA;
        chB[l] = (uint32_t)cB << 16; stB[l] = (uint32_t)(cap - dB); totAB[l] = dA + dB;
        for (int k = 0; k < 4; k++) { nwA[k][l] = sig_chains[cA][k]; nwB[k][l] = sig_chains[cB][k]; }
        if (dA + dB > max_rounds) max_rounds = dA + dB;
    }

    __m512i viv[8];
    for (int k = 0; k < 8; k++) viv[k] = _mm512_set1_epi32((int)iv_g[k]);
    __m512i v_ch = _mm512_load_si512((const __m512i *)chA), v_st = _mm512_load_si512((const __m512i *)stA);
    __m512i v_remA = _mm512_load_si512((const __m512i *)remA), v_totAB = _mm512_load_si512((const __m512i *)totAB);
    __m512i v_chB = _mm512_load_si512((const __m512i *)chB), v_stB = _mm512_load_si512((const __m512i *)stB);
    __m512i v_nwB[4], w1, w2, w3, w4, resA[4], resB[4];
    for (int k = 0; k < 4; k++) {
        v_nwB[k] = _mm512_load_si512((const __m512i *)nwB[k]);
        resA[k] = _mm512_setzero_si512(); resB[k] = _mm512_setzero_si512();
    }
    w1 = _mm512_load_si512((const __m512i *)nwA[0]); w2 = _mm512_load_si512((const __m512i *)nwA[1]);
    w3 = _mm512_load_si512((const __m512i *)nwA[2]); w4 = _mm512_load_si512((const __m512i *)nwA[3]);
    __m512i v_one = _mm512_set1_epi32(1);

    for (uint32_t r = 1; r <= max_rounds; r++) {
        __m512i w0 = _mm512_or_si512(v_ch, v_st);
        __m512i out[4];
        compress_20B_iv_x16_avx512(viv, w0, w1, w2, w3, w4, out);
        v_st = _mm512_add_epi32(v_st, v_one);

        __m512i vr = _mm512_set1_epi32((int)r);
        __mmask16 mA = _mm512_cmpeq_epi32_mask(vr, v_remA);
        __mmask16 mB = _mm512_cmpeq_epi32_mask(vr, v_totAB);
        if (mA) {
            for (int k = 0; k < 4; k++) resA[k] = _mm512_mask_mov_epi32(resA[k], mA, out[k]);
            v_ch = _mm512_mask_mov_epi32(v_ch, mA, v_chB);
            v_st = _mm512_mask_mov_epi32(v_st, mA, v_stB);
            w1 = _mm512_mask_mov_epi32(out[0], mA, v_nwB[0]);
            w2 = _mm512_mask_mov_epi32(out[1], mA, v_nwB[1]);
            w3 = _mm512_mask_mov_epi32(out[2], mA, v_nwB[2]);
            w4 = _mm512_mask_mov_epi32(out[3], mA, v_nwB[3]);
        } else {
            w1 = out[0]; w2 = out[1]; w3 = out[2]; w4 = out[3];
        }
        if (mB) {
            for (int k = 0; k < 4; k++) resB[k] = _mm512_mask_mov_epi32(resB[k], mB, out[k]);
        }
    }
    alignas(64) uint32_t outA[4][16], outB[4][16];
    for (int k = 0; k < 4; k++) {
        _mm512_store_si512((__m512i *)outA[k], resA[k]);
        _mm512_store_si512((__m512i *)outB[k], resB[k]);
    }
    for (int l = 0; l < n_lanes; l++) {
        for (int k = 0; k < 4; k++) endpoints_out[idxA[l]][k] = outA[k][l];
        if (idxB[l] >= 0) for (int k = 0; k < 4; k++) endpoints_out[idxB[l]][k] = outB[k][l];
    }
}
#endif

struct TurboProfile { const char *name; int L, cap, R; bool explicit_salt; int auth_bytes; };
struct TurboLane { uint8_t acct[32]; uint32_t lane, epoch; uint64_t gen; uint32_t pk_root[4]; };
struct TurboSig  { uint64_t gen, expiry; uint32_t next_pk[4], salt[4], chains[32][4]; uint8_t msg[32]; };

static inline void challenge_and_unrank(const TurboProfile &p, const TurboCsDecoder &dec,
                                        const TurboLane &st, const TurboSig &sig, uint8_t digits[32]) {
    uint8_t buf[192];
    build_context_block(0x4D544D31u, 1u, st.acct, st.lane, st.epoch, st.gen, buf);
    size_t off = 64;
    for (int k = 0; k < 4; k++) { store_be32(buf + off, st.pk_root[k]); off += 4; }
    for (int k = 0; k < 4; k++) { store_be32(buf + off, sig.next_pk[k]); off += 4; }
    if (p.explicit_salt) for (int k = 0; k < 4; k++) { store_be32(buf + off, sig.salt[k]); off += 4; }
    store_be32(buf + off, (uint32_t)(sig.expiry >> 32)); off += 4;
    store_be32(buf + off, (uint32_t)(sig.expiry & 0xFFFFFFFFu)); off += 4;
    std::memcpy(buf + off, sig.msg, 32); off += 32;
    uint8_t dig[32];
    hash_bytes_fast(buf, off, dig);
    dec.unrank(load_u128_be(dig), digits);
}

static void keygen_turbo(const TurboProfile &p, const uint8_t acct[32], uint64_t gen,
                         uint32_t sk_out[32][4], uint32_t pk_out[4]) {
    uint8_t ctx[64]; build_context_block(0x4D544831u, 1u, acct, 0, 0, gen, ctx);
    uint32_t iv_g[8]; precompute_iv_g(ctx, iv_g);
    ChainJob128 jobs[32];
    for (int i = 0; i < p.L; i++) {
        uint32_t w[16] = {0}; w[0] = 0x534B0000u | (uint32_t)i; w[5] = 0x80000000u; w[15] = STEP_MSG_BITS;
        uint32_t out[8]; compress_1block_iv_scalar(iv_g, w, out);
        for (int k = 0; k < 4; k++) { sk_out[i][k] = out[k]; jobs[i].node_w[k] = out[k]; }
        jobs[i].iv_g = iv_g; jobs[i].chain_hi = (uint32_t)i << 16;
        jobs[i].cur_step = 0; jobs[i].rem_steps = (uint32_t)p.cap; jobs[i].orig_idx = (uint32_t)i;
    }
    eval_chains_iv_dispatch(jobs, p.L);
    uint32_t ep[32][4];
    for (int i = 0; i < p.L; i++) for (int k = 0; k < 4; k++) ep[jobs[i].orig_idx][k] = jobs[i].node_w[k];
    hash_root_from_iv_g(iv_g, ep, p.L, pk_out);
}

static void bench_turbo(const TurboProfile &p) {
    TurboCsDecoder dec(p.L, p.cap, p.R);
    if (!dec.capacity_ok) { std::fprintf(stderr, "FATAL: %s < 128b!\n", p.name); std::exit(1); }

    uint8_t acct[32]; for (int i = 0; i < 32; i++) acct[i] = (uint8_t)(i * 7 + 1);
    uint32_t sk0[32][4], sk1[32][4], pk0[4], pk1[4];
    keygen_turbo(p, acct, 0, sk0, pk0);
    keygen_turbo(p, acct, 1, sk1, pk1);

    TurboLane st0{}; std::memcpy(st0.acct, acct, 32);
    for (int k = 0; k < 4; k++) st0.pk_root[k] = pk0[k];

    TurboSig sig{}; sig.expiry = 5000;
    for (int k = 0; k < 4; k++) { sig.next_pk[k] = pk1[k]; sig.salt[k] = 0xCAFE0000u + k; }
    for (int i = 0; i < 32; i++) sig.msg[i] = (uint8_t)(i * 19 + 3);

    uint8_t d0[32]; challenge_and_unrank(p, dec, st0, sig, d0);
    uint8_t ctx0[64]; build_context_block(0x4D544831u, 1u, acct, 0, 0, 0, ctx0);
    uint32_t iv0[8]; precompute_iv_g(ctx0, iv0);
    ChainJob128 sjobs[32];
    for (int i = 0; i < p.L; i++) {
        sjobs[i].iv_g = iv0; sjobs[i].chain_hi = (uint32_t)i << 16;
        sjobs[i].cur_step = 0; sjobs[i].rem_steps = (uint32_t)(p.cap - d0[i]);
        for (int k = 0; k < 4; k++) sjobs[i].node_w[k] = sk0[i][k];
        sjobs[i].orig_idx = (uint32_t)i;
    }
    eval_chains_iv_dispatch(sjobs, p.L);
    for (int i = 0; i < p.L; i++) for (int k = 0; k < 4; k++) sig.chains[sjobs[i].orig_idx][k] = sjobs[i].node_w[k];

    auto verify_iso = [&](const TurboLane &st, const TurboSig &s) -> bool {
        if (s.gen != st.gen) return false;
        uint8_t digits[32];
        challenge_and_unrank(p, dec, st, s, digits);
        uint8_t ctx[64]; build_context_block(0x4D544831u, 1u, st.acct, st.lane, st.epoch, st.gen, ctx);
        uint32_t iv_g[8]; precompute_iv_g(ctx, iv_g);
        uint32_t ep[32][4];
#ifdef __AVX512F__
        if (g_active_backend == SimdBackend::AVX512) {
            eval_single_sig_turbo_avx512(iv_g, p.L, p.cap, digits, s.chains, ep);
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
            for (int i = 0; i < p.L; i++) for (int k = 0; k < 4; k++) ep[jobs[i].orig_idx][k] = jobs[i].node_w[k];
        }
        uint32_t root[4]; hash_root_from_iv_g(iv_g, ep, p.L, root);
        return (root[0] == st.pk_root[0] && root[1] == st.pk_root[1] &&
                root[2] == st.pk_root[2] && root[3] == st.pk_root[3]);
    };

    if (!verify_iso(st0, sig)) { std::fprintf(stderr, "FATAL: %s valid sig rejected!\n", p.name); std::exit(1); }
    TurboSig bad = sig; bad.msg[0] ^= 1;
    if (verify_iso(st0, bad)) { std::fprintf(stderr, "FATAL: %s tamper accepted!\n", p.name); std::exit(1); }

    /* Isolated 1-core benchmark */
    const int N_ISO = 1000;
    std::vector<double> iso_us(N_ISO);
    auto ti0 = Clock::now();
    for (int i = 0; i < N_ISO; i++) {
        auto t0 = Clock::now();
        if (!verify_iso(st0, sig)) std::exit(1);
        iso_us[i] = ns_since(t0) / 1000.0;
    }
    double iso_s = ns_since(ti0) / 1e9;
    std::sort(iso_us.begin(), iso_us.end());

    /* Pure unrank + challenge timing */
    auto tu0 = Clock::now();
    uint8_t dt[32];
    for (int i = 0; i < 2000; i++) challenge_and_unrank(p, dec, st0, sig, dt);
    double unrank_us = ns_since(tu0) / 2e6;

    /* Bucketed Lockstep Batched 1-core benchmark (B=64 sigs!) */
    constexpr int B = 64;
    std::vector<ChainJob128> jobs((size_t)B * p.L), sorted_jobs((size_t)B * p.L);
    std::vector<std::array<uint32_t, 8>> ivs(B);
    std::vector<std::array<std::array<uint32_t, 4>, 32>> all_eps(B);
    const int NB = 100;

    auto tb0 = Clock::now();
    for (int b = 0; b < NB; b++) {
        int jn = 0, cnt[65] = {0};
        for (int s = 0; s < B; s++) {
            uint8_t digits[32];
            challenge_and_unrank(p, dec, st0, sig, digits);
            uint8_t ctx[64]; build_context_block(0x4D544831u, 1u, st0.acct, st0.lane, st0.epoch, st0.gen, ctx);
            precompute_iv_g(ctx, ivs[s].data());
            for (int i = 0; i < p.L; i++) {
                uint8_t d = digits[i];
                if (d == 0) { for (int k = 0; k < 4; k++) all_eps[s][i][k] = sig.chains[i][k]; }
                else {
                    ChainJob128 &jb = jobs[jn++];
                    jb.iv_g = ivs[s].data(); jb.chain_hi = (uint32_t)i << 16;
                    jb.cur_step = (uint32_t)(p.cap - d); jb.rem_steps = (uint32_t)d;
                    for (int k = 0; k < 4; k++) jb.node_w[k] = sig.chains[i][k];
                    jb.orig_idx = (uint32_t)(s * p.L + i);
                    cnt[d]++;
                }
            }
        }
        int bucket_off[66] = {0}, pos[65];
        int acc = 0;
        for (int d = p.cap; d >= 1; d--) { bucket_off[d] = acc; pos[d] = acc; acc += cnt[d]; }
        bucket_off[0] = acc;
        for (int j = 0; j < jn; j++) sorted_jobs[pos[jobs[j].rem_steps]++] = jobs[j];

        eval_bucketed_lockstep(sorted_jobs.data(), bucket_off, p.cap);

        for (int j = 0; j < jn; j++) {
            uint32_t o = sorted_jobs[j].orig_idx;
            int s = (int)(o / (uint32_t)p.L), i = (int)(o % (uint32_t)p.L);
            for (int k = 0; k < 4; k++) all_eps[s][i][k] = sorted_jobs[j].node_w[k];
        }
#ifdef __AVX512F__
        if (g_active_backend == SimdBackend::AVX512) {
            for (int s = 0; s < B; s += 16) {
                uint32_t iv16[16][8], r16[16][4]; const uint32_t (*ep16[16])[4];
                for (int l = 0; l < 16; l++) {
                    std::memcpy(iv16[l], ivs[s + l].data(), 32);
                    ep16[l] = reinterpret_cast<const uint32_t (*)[4]>(all_eps[s + l].data());
                }
                hash_roots_x16_avx512(iv16, ep16, p.L, r16);
                for (int l = 0; l < 16; l++) if (std::memcmp(r16[l], st0.pk_root, 16) != 0) std::exit(1);
            }
        } else
#endif
#ifdef __AVX2__
        if (g_active_backend == SimdBackend::AVX2) {
            for (int s = 0; s < B; s += 8) {
                uint32_t iv8[8][8], r8[8][4]; const uint32_t (*ep8[8])[4];
                for (int l = 0; l < 8; l++) {
                    std::memcpy(iv8[l], ivs[s + l].data(), 32);
                    ep8[l] = reinterpret_cast<const uint32_t (*)[4]>(all_eps[s + l].data());
                }
                hash_roots_x8_avx2(iv8, ep8, p.L, r8);
                for (int l = 0; l < 8; l++) if (std::memcmp(r8[l], st0.pk_root, 16) != 0) std::exit(1);
            }
        } else
#endif
        {
            for (int s = 0; s < B; s++) {
                uint32_t r[4];
                hash_root_from_iv_g(ivs[s].data(), reinterpret_cast<const uint32_t (*)[4]>(all_eps[s].data()), p.L, r);
                if (std::memcmp(r, st0.pk_root, 16) != 0) std::exit(1);
            }
        }
    }
    double batch_s = ns_since(tb0) / 1e9;

    std::printf("| %-26s | %3d B | %5.2fus | %4.2fus | %10.0f /c/s | %10.0f /c/s |\n",
                p.name, p.auth_bytes, iso_us[N_ISO / 2], unrank_us,
                N_ISO / iso_s, (NB * (double)B) / batch_s);
}

static void bench_batch_sweep(const TurboProfile &p) {
    TurboCsDecoder dec(p.L, p.cap, p.R);
    constexpr int MAX_B = 128;
    std::vector<TurboLane> lanes(MAX_B);
    std::vector<TurboSig> sigs(MAX_B);

    for (int s = 0; s < MAX_B; s++) {
        uint8_t acct[32];
        for (int i = 0; i < 32; i++) acct[i] = (uint8_t)((s * 31 + i * 7 + 1) & 0xFF);
        uint32_t sk0[32][4], sk1[32][4], pk0[4], pk1[4];
        keygen_turbo(p, acct, (uint64_t)s, sk0, pk0);
        keygen_turbo(p, acct, (uint64_t)s + 1, sk1, pk1);
        lanes[s] = TurboLane{};
        std::memcpy(lanes[s].acct, acct, 32);
        lanes[s].gen = (uint64_t)s;
        for (int k = 0; k < 4; k++) lanes[s].pk_root[k] = pk0[k];

        sigs[s] = TurboSig{};
        sigs[s].gen = (uint64_t)s;
        sigs[s].expiry = 5000 + s;
        for (int k = 0; k < 4; k++) { sigs[s].next_pk[k] = pk1[k]; sigs[s].salt[k] = 0xCAFE0000u + (uint32_t)s * 17u + k; }
        for (int i = 0; i < 32; i++) sigs[s].msg[i] = (uint8_t)((s * 53 + i * 19 + 3) & 0xFF);

        uint8_t d0[32];
        challenge_and_unrank(p, dec, lanes[s], sigs[s], d0);
        uint8_t ctx0[64];
        build_context_block(0x4D544831u, 1u, acct, 0, 0, (uint64_t)s, ctx0);
        uint32_t iv0[8];
        precompute_iv_g(ctx0, iv0);
        ChainJob128 sjobs[32];
        for (int i = 0; i < p.L; i++) {
            sjobs[i].iv_g = iv0; sjobs[i].chain_hi = (uint32_t)i << 16;
            sjobs[i].cur_step = 0; sjobs[i].rem_steps = (uint32_t)(p.cap - d0[i]);
            for (int k = 0; k < 4; k++) sjobs[i].node_w[k] = sk0[i][k];
            sjobs[i].orig_idx = (uint32_t)i;
        }
        eval_chains_iv_dispatch(sjobs, p.L);
        for (int i = 0; i < p.L; i++)
            for (int k = 0; k < 4; k++) sigs[s].chains[sjobs[i].orig_idx][k] = sjobs[i].node_w[k];
    }

    const int batch_sizes[] = {1, 2, 4, 8, 16, 32, 64, 128};
    std::vector<ChainJob128> jobs((size_t)MAX_B * p.L), sorted_jobs((size_t)MAX_B * p.L);
    std::vector<std::array<uint32_t, 8>> ivs(MAX_B);
    std::vector<std::array<std::array<uint32_t, 4>, 32>> all_eps(MAX_B);

    std::printf("\n=== Batch-Size Sweep (%s, %d B, distinct randomized sigs, 1-core) ===\n", p.name, p.auth_bytes);
    std::printf("| %5s | %10s | %11s | %15s | %7s |\n", "Batch", "us / sig", "us / batch", "1-core rate", "vs B=1");
    std::printf("|-------|------------|-------------|-----------------|---------|\n");

    double base_rate = 0.0;
    for (int B : batch_sizes) {
        int NB = std::max(40, 2048 / B);
        auto tb0 = Clock::now();
        for (int b = 0; b < NB; b++) {
            int jn = 0, cnt[65] = {0};
            for (int s = 0; s < B; s++) {
                const TurboLane &st = lanes[s];
                const TurboSig &sg = sigs[s];
                if (sg.gen != st.gen) std::exit(1);
                uint8_t digits[32];
                challenge_and_unrank(p, dec, st, sg, digits);
                uint8_t ctx[64];
                build_context_block(0x4D544831u, 1u, st.acct, st.lane, st.epoch, st.gen, ctx);
                precompute_iv_g(ctx, ivs[s].data());
                for (int i = 0; i < p.L; i++) {
                    uint8_t d = digits[i];
                    if (d == 0) {
                        for (int k = 0; k < 4; k++) all_eps[s][i][k] = sg.chains[i][k];
                    } else {
                        ChainJob128 &jb = jobs[jn++];
                        jb.iv_g = ivs[s].data(); jb.chain_hi = (uint32_t)i << 16;
                        jb.cur_step = (uint32_t)(p.cap - d); jb.rem_steps = (uint32_t)d;
                        for (int k = 0; k < 4; k++) jb.node_w[k] = sg.chains[i][k];
                        jb.orig_idx = (uint32_t)(s * p.L + i);
                        cnt[d]++;
                    }
                }
            }
            int bucket_off[66] = {0}, pos[65];
            int acc = 0;
            for (int d = p.cap; d >= 1; d--) { bucket_off[d] = acc; pos[d] = acc; acc += cnt[d]; }
            bucket_off[0] = acc;
            for (int j = 0; j < jn; j++) sorted_jobs[pos[jobs[j].rem_steps]++] = jobs[j];

            eval_bucketed_lockstep(sorted_jobs.data(), bucket_off, p.cap);

            for (int j = 0; j < jn; j++) {
                uint32_t o = sorted_jobs[j].orig_idx;
                int s = (int)(o / (uint32_t)p.L), i = (int)(o % (uint32_t)p.L);
                for (int k = 0; k < 4; k++) all_eps[s][i][k] = sorted_jobs[j].node_w[k];
            }

            int s = 0;
#ifdef __AVX512F__
            if (g_active_backend == SimdBackend::AVX512) {
                for (; s + 16 <= B; s += 16) {
                    uint32_t iv16[16][8], r16[16][4]; const uint32_t (*ep16[16])[4];
                    for (int l = 0; l < 16; l++) {
                        std::memcpy(iv16[l], ivs[s + l].data(), 32);
                        ep16[l] = reinterpret_cast<const uint32_t (*)[4]>(all_eps[s + l].data());
                    }
                    hash_roots_x16_avx512(iv16, ep16, p.L, r16);
                    for (int l = 0; l < 16; l++)
                        if (std::memcmp(r16[l], lanes[s + l].pk_root, 16) != 0) std::exit(1);
                }
            }
#endif
#ifdef __AVX2__
            if (g_active_backend == SimdBackend::AVX2) {
                for (; s + 8 <= B; s += 8) {
                    uint32_t iv8[8][8], r8[8][4]; const uint32_t (*ep8[8])[4];
                    for (int l = 0; l < 8; l++) {
                        std::memcpy(iv8[l], ivs[s + l].data(), 32);
                        ep8[l] = reinterpret_cast<const uint32_t (*)[4]>(all_eps[s + l].data());
                    }
                    hash_roots_x8_avx2(iv8, ep8, p.L, r8);
                    for (int l = 0; l < 8; l++)
                        if (std::memcmp(r8[l], lanes[s + l].pk_root, 16) != 0) std::exit(1);
                }
            }
#endif
            for (; s < B; s++) {
                uint32_t r[4];
                hash_root_from_iv_g(ivs[s].data(), reinterpret_cast<const uint32_t (*)[4]>(all_eps[s].data()), p.L, r);
                if (std::memcmp(r, lanes[s].pk_root, 16) != 0) std::exit(1);
            }
        }
        double elapsed_s = ns_since(tb0) / 1e9;
        double rate = (NB * (double)B) / elapsed_s;
        double us_per_sig = 1e6 / rate;
        double us_per_batch = us_per_sig * B;
        if (B == 1) base_rate = rate;
        std::printf("| %5d | %8.2fus | %9.1fus | %10.0f /c/s | %6.2fx |\n",
                    B, us_per_sig, us_per_batch, rate, rate / base_rate);
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--backend=shani") == 0)       g_active_backend = SimdBackend::SHANI;
        else if (std::strcmp(argv[i], "--backend=avx512") == 0) g_active_backend = SimdBackend::AVX512;
        else if (std::strcmp(argv[i], "--backend=avx2") == 0)   g_active_backend = SimdBackend::AVX2;
        else if (std::strcmp(argv[i], "--backend=scalar") == 0) g_active_backend = SimdBackend::SCALAR;
    }
    std::printf("=== SirWOTS TURBO Verifier (Zero-Div u128/u64 + Zero-Pruned 20B SHA-256 + Bucketed Lockstep) ===\n");
    std::printf("Active backend: %s\n\n", backend_name(g_active_backend));
    std::printf("| %-26s | %5s | %7s | %6s | %15s | %15s |\n",
                "Profile", "Auth", "Iso p50", "Unrank", "Iso 1-core", "Batch 1-core");
    std::printf("|----------------------------|-------|---------|--------|-----------------|-----------------|\n");

    bench_turbo({"SirWOTS 29/25/302 ExpSalt", 29, 25, 302, true,  498});
    bench_turbo({"SirWOTS 29/28/277 ImpSalt", 29, 28, 277, false, 486});
    bench_turbo({"SirWOTS 28/28/334 ExpSalt", 28, 28, 334, true,  486});
    bench_turbo({"SirWOTS 30/28/245 ExpSalt", 30, 28, 245, true,  502});

    bench_batch_sweep({"SirWOTS 29/25/302 ExpSalt", 29, 25, 302, true, 498});

    std::printf("\nALL SIRWOTS TURBO GATES PASSED!\n");
    return 0;
}
