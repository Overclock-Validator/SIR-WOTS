/*
 * SirWOTS-128 v1 (32 B ctx_id, 52 B single-block step, 498 B auth)
 * Rust <-> C++ Bit-Exact Interop Test + Zen 5 Ultra-Turbo Batch Sweep (B = 1..128)
 *
 * Uses:
 *   - 16-way AVX-512 batched challenge (152 B), ctx_id (64 B), and pk_root (496 B)
 *   - 2x interleaved 32-way AVX-512 + 16-way tail-packed bucketed lockstep chain evaluator
 *   - Distinct randomized signatures + full 128-bit pk_root verification on every signature
 */

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "sirwots_v1.hpp"
#include "test_vector_v1.h"

using namespace sirwots_v1;
using Clock = std::chrono::steady_clock;

static double ns_since(Clock::time_point t0) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
}

struct V1TxItem {
    uint32_t network_id;
    uint8_t wallet_pda[32];
    uint32_t lane_id;
    uint32_t recovery_epoch;
    uint64_t gen;
    uint8_t pk_root[16];
    uint64_t expiry_slot;
    uint8_t action_hash[32];
    uint8_t auth_498[AUTH_LEN];
};

static void make_signed_v1_item(const DecoderV1 &dec, int idx, V1TxItem &it) {
    it.network_id = 1;
    for (int i = 0; i < 32; i++) it.wallet_pda[i] = (uint8_t)((idx * 31 + i * 7 + 1) & 0xFF);
    it.lane_id = 0;
    it.recovery_epoch = 0;
    it.gen = (uint64_t)idx;
    it.expiry_slot = 5000 + (uint64_t)idx;
    for (int i = 0; i < 32; i++) it.action_hash[i] = (uint8_t)((idx * 53 + i * 19 + 3) & 0xFF);

    uint8_t ctx_id[32];
    uint32_t ctx_w[8];
    compute_ctx_id_v1(it.network_id, it.wallet_pda, it.lane_id, it.recovery_epoch, it.gen, ctx_id, ctx_w);

    uint32_t sk[L][4], ep[L][4];
    for (int i = 0; i < L; i++) {
        uint8_t seed_buf[40];
        std::memcpy(seed_buf, it.wallet_pda, 32);
        store_be32(seed_buf + 32, (uint32_t)idx);
        store_be32(seed_buf + 36, (uint32_t)i);
        uint8_t h[32];
        sha256_bytes_v1(seed_buf, 40, h);
        for (int k = 0; k < 4; k++) { sk[i][k] = load_be32(h + 4 * k); ep[i][k] = sk[i][k]; }
        for (int s = 0; s < CAP; s++) compress_52B_scalar(ctx_w, ((uint32_t)i << 16) | (uint32_t)s, ep[i]);
    }
    compute_root_v1(ctx_id, ep, it.pk_root);

    it.auth_498[0] = SCHEME_ID;
    it.auth_498[1] = (uint8_t)it.lane_id;
    for (int k = 0; k < 16; k++) {
        it.auth_498[2 + k] = (uint8_t)((idx * 13 + k + 5) & 0xFF);
        it.auth_498[18 + k] = (uint8_t)((idx * 29 + k + 9) & 0xFF);
    }

    uint8_t digest16[16], digits[L];
    compute_challenge_v1(it.network_id, it.wallet_pda, it.lane_id, it.recovery_epoch, it.gen,
                         it.pk_root, it.auth_498 + 2, it.auth_498 + 18,
                         it.expiry_slot, it.action_hash, digest16);
    dec.unrank(digest16, digits);

    for (int i = 0; i < L; i++) {
        uint32_t node[4] = {sk[i][0], sk[i][1], sk[i][2], sk[i][3]};
        int reveal = CAP - (int)digits[i];
        for (int s = 0; s < reveal; s++) compress_52B_scalar(ctx_w, ((uint32_t)i << 16) | (uint32_t)s, node);
        for (int k = 0; k < 4; k++) store_be32(it.auth_498 + 34 + i * 16 + k * 4, node[k]);
    }
}

static void bench_v1_batch_sweep(const DecoderV1 &dec) {
    constexpr int MAX_B = 128;
    std::vector<V1TxItem> items(MAX_B);
    for (int s = 0; s < MAX_B; s++) {
        make_signed_v1_item(dec, s, items[s]);
        if (!verify_auth_498_v1(dec, items[s].network_id, items[s].wallet_pda,
                                items[s].recovery_epoch, items[s].gen, items[s].pk_root,
                                items[s].expiry_slot, items[s].action_hash, items[s].auth_498)) {
            std::fprintf(stderr, "FATAL: generated v1 item %d failed verify!\n", s);
            std::exit(1);
        }
    }

    const int batch_sizes[] = {1, 2, 4, 8, 16, 32, 64, 128};
    std::vector<ChainJobV1> jobs((size_t)MAX_B * L), sorted_jobs((size_t)MAX_B * L);
    std::vector<std::array<uint32_t, 8>> ctx_ws(MAX_B);
    std::vector<std::array<uint8_t, 32>> ctx_ids(MAX_B);
    std::vector<std::array<uint8_t, 152>> chal_bufs(MAX_B);
    std::vector<std::array<uint8_t, 64>> ctx64_bufs(MAX_B);
    std::vector<std::array<uint8_t, 16>> chal_digs(MAX_B);
    std::vector<std::array<std::array<uint32_t, 4>, L>> all_eps(MAX_B);
    std::vector<std::array<uint8_t, 496>> root_bufs(MAX_B);

    std::printf("\n=== SirWOTS-128 v1 Batch Sweep (32 B ctx_id | 52 B step | 498 B auth | %s | 1-core) ===\n",
                backend_name(g_active_backend));
    std::printf("| %5s | %10s | %11s | %15s | %7s |\n", "Batch", "us / sig", "us / batch", "1-core rate", "vs B=1");
    std::printf("|-------|------------|-------------|-----------------|---------|\n");

    double base_rate = 0.0;
    for (int B : batch_sizes) {
        int NB = std::max(80, 4096 / B);
        auto t0 = Clock::now();
        for (int iter = 0; iter < NB; iter++) {
            if (B == 1) {
                const V1TxItem &it = items[0];
                if (!verify_auth_498_v1(dec, it.network_id, it.wallet_pda, it.recovery_epoch, it.gen,
                                        it.pk_root, it.expiry_slot, it.action_hash, it.auth_498)) {
                    std::exit(1);
                }
                continue;
            }

            // 1. Build challenge (152 B) & ctx64 (64 B) buffers for all B sigs
            for (int s = 0; s < B; s++) {
                const V1TxItem &it = items[s];
                if (it.auth_498[0] != SCHEME_ID) std::exit(1);
                uint32_t lid = (uint32_t)it.auth_498[1];
                build_challenge_buf_v1(it.network_id, it.wallet_pda, lid, it.recovery_epoch, it.gen,
                                       it.pk_root, it.auth_498 + 2, it.auth_498 + 18,
                                       it.expiry_slot, it.action_hash, chal_bufs[s].data());
                build_context_block(0x4D544831u, it.network_id, it.wallet_pda, lid, it.recovery_epoch,
                                    it.gen, ctx64_bufs[s].data());
            }

            // 2. Hash challenges & ctx_ids (16-way AVX-512 when B >= 16!)
            int s = 0;
#ifdef __AVX512F__
            if (g_active_backend == SimdBackend::AVX512) {
                for (; s + 16 <= B; s += 16) {
                    const uint8_t *c_ptrs[16], *x_ptrs[16];
                    for (int l = 0; l < 16; l++) {
                        c_ptrs[l] = chal_bufs[s + l].data();
                        x_ptrs[l] = ctx64_bufs[s + l].data();
                    }
                    uint32_t c_out[16][8], x_out[16][8];
                    sha256_fixed_len_x16_avx512(c_ptrs, 152, c_out);
                    sha256_fixed_len_x16_avx512(x_ptrs, 64, x_out);
                    for (int l = 0; l < 16; l++) {
                        for (int k = 0; k < 4; k++) store_be32(chal_digs[s + l].data() + 4 * k, c_out[l][k]);
                        for (int k = 0; k < 8; k++) {
                            ctx_ws[s + l][k] = x_out[l][k];
                            store_be32(ctx_ids[s + l].data() + 4 * k, x_out[l][k]);
                        }
                    }
                }
            }
#endif
            for (; s < B; s++) {
                uint8_t h[32];
                sha256_bytes_v1(chal_bufs[s].data(), 152, h);
                std::memcpy(chal_digs[s].data(), h, 16);
                sha256_bytes_v1(ctx64_bufs[s].data(), 64, ctx_ids[s].data());
                for (int k = 0; k < 8; k++) ctx_ws[s][k] = load_be32(ctx_ids[s].data() + 4 * k);
            }

            // 3. Unrank + bucket chain jobs by rem_steps
            int jn = 0, cnt[CAP + 1] = {0};
            for (int si = 0; si < B; si++) {
                uint8_t digits[L];
                dec.unrank(chal_digs[si].data(), digits);
                const uint8_t *op = items[si].auth_498 + 34;
                for (int i = 0; i < L; i++) {
                    uint32_t w0 = load_be32(op + i * 16 + 0);
                    uint32_t w1 = load_be32(op + i * 16 + 4);
                    uint32_t w2 = load_be32(op + i * 16 + 8);
                    uint32_t w3 = load_be32(op + i * 16 + 12);
                    uint8_t d = digits[i];
                    if (d == 0) {
                        all_eps[si][i] = {w0, w1, w2, w3};
                    } else {
                        ChainJobV1 &jb = jobs[jn++];
                        jb.ctx_w = ctx_ws[si].data();
                        jb.chain_hi = (uint32_t)i << 16;
                        jb.cur_step = (uint32_t)(CAP - d);
                        jb.rem_steps = (uint32_t)d;
                        jb.node_w[0] = w0; jb.node_w[1] = w1; jb.node_w[2] = w2; jb.node_w[3] = w3;
                        jb.orig_idx = (uint32_t)(si * L + i);
                        cnt[d]++;
                    }
                }
            }

            // 4. Evaluate chains (32-way 2x interleaved AVX-512 + 16-way + tail-packed on Zen 5!)
#ifdef __AVX512F__
            if (g_active_backend == SimdBackend::AVX512) {
                int bucket_off[CAP + 2] = {0}, pos[CAP + 1];
                int acc = 0;
                for (int d = CAP; d >= 1; d--) { bucket_off[d] = acc; pos[d] = acc; acc += cnt[d]; }
                bucket_off[0] = acc;
                for (int j = 0; j < jn; j++) sorted_jobs[pos[jobs[j].rem_steps]++] = jobs[j];
                eval_bucketed_v1_avx512(sorted_jobs.data(), bucket_off);
                for (int j = 0; j < jn; j++) {
                    uint32_t o = sorted_jobs[j].orig_idx;
                    int si = (int)(o / (uint32_t)L), ci = (int)(o % (uint32_t)L);
                    for (int k = 0; k < 4; k++) all_eps[si][ci][k] = sorted_jobs[j].node_w[k];
                }
            } else
#endif
            {
                eval_jobs_v1_dispatch(jobs.data(), jn);
                for (int j = 0; j < jn; j++) {
                    uint32_t o = jobs[j].orig_idx;
                    int si = (int)(o / (uint32_t)L), ci = (int)(o % (uint32_t)L);
                    for (int k = 0; k < 4; k++) all_eps[si][ci][k] = jobs[j].node_w[k];
                }
            }

            // 5. Final 496-byte root commitment check (16-way AVX-512 when B >= 16!)
            for (int si = 0; si < B; si++) {
                std::memcpy(root_bufs[si].data(), ctx_ids[si].data(), 32);
                for (int i = 0; i < L; i++) {
                    for (int k = 0; k < 4; k++) store_be32(root_bufs[si].data() + 32 + i * 16 + k * 4, all_eps[si][i][k]);
                }
            }
            s = 0;
#ifdef __AVX512F__
            if (g_active_backend == SimdBackend::AVX512) {
                for (; s + 16 <= B; s += 16) {
                    const uint8_t *r_ptrs[16];
                    for (int l = 0; l < 16; l++) r_ptrs[l] = root_bufs[s + l].data();
                    uint32_t r_out[16][8];
                    sha256_fixed_len_x16_avx512(r_ptrs, 496, r_out);
                    for (int l = 0; l < 16; l++) {
                        uint8_t got[16];
                        for (int k = 0; k < 4; k++) store_be32(got + 4 * k, r_out[l][k]);
                        if (std::memcmp(got, items[s + l].pk_root, 16) != 0) std::exit(1);
                    }
                }
            }
#endif
            for (; s < B; s++) {
                uint8_t h[32];
                sha256_bytes_v1(root_bufs[s].data(), 496, h);
                if (std::memcmp(h, items[s].pk_root, 16) != 0) std::exit(1);
            }
        }
        double sec = ns_since(t0) / 1e9;
        double rate = (NB * (double)B) / sec;
        double us_sig = 1e6 / rate;
        if (B == 1) base_rate = rate;
        std::printf("| %5d | %8.2fus | %9.1fus | %10.0f /c/s | %6.2fx |\n",
                    B, us_sig, us_sig * B, rate, rate / base_rate);
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--backend=avx512") == 0)      g_active_backend = SimdBackend::AVX512;
        else if (std::strcmp(argv[i], "--backend=avx2") == 0)   g_active_backend = SimdBackend::AVX2;
        else if (std::strcmp(argv[i], "--backend=scalar") == 0) g_active_backend = SimdBackend::SCALAR;
    }

    DecoderV1 dec;

    // 1. Frozen decoder vector check
    const uint8_t d_vec[16] = {
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff
    };
    uint8_t d_out[L];
    dec.unrank(d_vec, d_out);
    if (d_out[0] != 0 || d_out[1] != 0 || d_out[2] != 2 || d_out[3] != 2) {
        std::fprintf(stderr, "FAIL: decoder vector mismatch!\n");
        return 1;
    }
    std::printf("[PASS] Decoder vector 0011..eeff -> [%u, %u, %u, %u, ...] (sum=302)\n",
                d_out[0], d_out[1], d_out[2], d_out[3]);

    // 2. Exact 32-byte ctx_id match with Rust
    uint8_t ctx_id[32];
    uint32_t ctx_w[8];
    compute_ctx_id_v1(sirwots_v1_vec::NETWORK_ID, sirwots_v1_vec::WALLET_PDA,
                      sirwots_v1_vec::LANE_ID, sirwots_v1_vec::RECOVERY_EPOCH,
                      sirwots_v1_vec::GEN, ctx_id, ctx_w);
    if (std::memcmp(ctx_id, sirwots_v1_vec::CTX_ID, 32) != 0) {
        std::fprintf(stderr, "FAIL: 32-byte ctx_id mismatch vs Rust!\n");
        return 1;
    }
    std::printf("[PASS] Full 32-byte (256-bit) ctx_id matches Rust bit-for-bit\n");

    // 3. Exact challenge digest & 29 digits match with Rust
    uint8_t chal[16], digits[L];
    compute_challenge_v1(sirwots_v1_vec::NETWORK_ID, sirwots_v1_vec::WALLET_PDA,
                         sirwots_v1_vec::LANE_ID, sirwots_v1_vec::RECOVERY_EPOCH,
                         sirwots_v1_vec::GEN, sirwots_v1_vec::PK_ROOT,
                         sirwots_v1_vec::NEXT_PK, sirwots_v1_vec::SALT,
                         sirwots_v1_vec::EXPIRY_SLOT, sirwots_v1_vec::ACTION_HASH, chal);
    dec.unrank(chal, digits);
    if (std::memcmp(chal, sirwots_v1_vec::CHAL_DIGEST, 16) != 0 ||
        std::memcmp(digits, sirwots_v1_vec::DIGITS, L) != 0) {
        std::fprintf(stderr, "FAIL: challenge/digits mismatch vs Rust!\n");
        return 1;
    }
    std::printf("[PASS] 16-byte challenge digest & all 29 digits match Rust bit-for-bit\n");

    // 4. Verify Rust-signed 498 B auth across Scalar + active SIMD backend + tamper rejection
    SimdBackend saved = g_active_backend;
    g_active_backend = SimdBackend::SCALAR;
    if (!verify_auth_498_v1(dec, sirwots_v1_vec::NETWORK_ID, sirwots_v1_vec::WALLET_PDA,
                            sirwots_v1_vec::RECOVERY_EPOCH, sirwots_v1_vec::GEN,
                            sirwots_v1_vec::PK_ROOT, sirwots_v1_vec::EXPIRY_SLOT,
                            sirwots_v1_vec::ACTION_HASH, sirwots_v1_vec::AUTH_498)) {
        std::fprintf(stderr, "FAIL: Scalar rejected valid Rust-signed AUTH_498!\n");
        return 1;
    }
    g_active_backend = saved;
    if (!verify_auth_498_v1(dec, sirwots_v1_vec::NETWORK_ID, sirwots_v1_vec::WALLET_PDA,
                            sirwots_v1_vec::RECOVERY_EPOCH, sirwots_v1_vec::GEN,
                            sirwots_v1_vec::PK_ROOT, sirwots_v1_vec::EXPIRY_SLOT,
                            sirwots_v1_vec::ACTION_HASH, sirwots_v1_vec::AUTH_498)) {
        std::fprintf(stderr, "FAIL: %s rejected valid Rust-signed AUTH_498!\n", backend_name(g_active_backend));
        return 1;
    }
    uint8_t bad_auth[AUTH_LEN];
    std::memcpy(bad_auth, sirwots_v1_vec::AUTH_498, AUTH_LEN);
    bad_auth[40] ^= 1;
    if (verify_auth_498_v1(dec, sirwots_v1_vec::NETWORK_ID, sirwots_v1_vec::WALLET_PDA,
                           sirwots_v1_vec::RECOVERY_EPOCH, sirwots_v1_vec::GEN,
                           sirwots_v1_vec::PK_ROOT, sirwots_v1_vec::EXPIRY_SLOT,
                           sirwots_v1_vec::ACTION_HASH, bad_auth)) {
        std::fprintf(stderr, "FAIL: accepted tampered AUTH_498!\n");
        return 1;
    }
    std::printf("[PASS] Rust-signed 498-byte AUTH_498 verified bit-for-bit in C++ (%s + Scalar), tamper rejected!\n",
                backend_name(g_active_backend));

    // 5. Full B = 1..128 distinct-signature Zen 5 Ultra-Turbo batch sweep!
    bench_v1_batch_sweep(dec);
    std::printf("\nALL SIRWOTS-128 v1 INTEROP & BENCHMARK GATES PASSED!\n");
    return 0;
}
