/*
 * Mithril RotWOTS-128 — Focused Benchmark Suite
 *
 * Design specification:
 *   - Hash-node width : 128 bits (16 B)
 *   - Domain sep      : SLH-DSA-style SHA-256 prefix precomputation IV_g over full 64B context
 *                       (zero account-ID truncation, 100% standard FIPS 180-4 SHA-256!)
 *   - Message encoding: Randomized direct constant-sum (>= 128 bits exact capacity, zero grinding)
 *                       Tests BOTH explicit 16 B salt (conservative control) and implicit PK_{g+1} salt
 *   - Key construction: Independent rotating one-time keys, 24 B mutable state per lane
 *   - Backends        : SHA-NI 2-way interleaved, AVX-512 16-way (vpternlogd), AVX2 8-way
 *   - Metric          : Verifications / core / sec (isolated 1-core & batched 1-core) + sign/keygen
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <openssl/sha.h>
#include "rotwots_sha256.hpp"

using namespace mithril_rotwots_sha256;
using Clock = std::chrono::steady_clock;

static double ns_since(Clock::time_point t0) {
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
}

/* Exact 256-bit unsigned int for exact >= 128-bit DP unranking */
struct U256 {
    uint64_t w[4] = {0, 0, 0, 0};
    static U256 from_u64(uint64_t v) { U256 r; r.w[0] = v; return r; }
    static U256 from_u128_bytes_be(const uint8_t b[16]) {
        U256 r;
        uint64_t hi = 0, lo = 0;
        for (int i = 0; i < 8; i++) hi = (hi << 8) | b[i];
        for (int i = 0; i < 8; i++) lo = (lo << 8) | b[8 + i];
        r.w[0] = lo; r.w[1] = hi;
        return r;
    }
    bool ge_2_128() const { return (w[2] | w[3]) != 0; }
    bool operator>=(const U256 &o) const {
        for (int i = 3; i >= 0; i--) if (w[i] != o.w[i]) return w[i] > o.w[i];
        return true;
    }
    U256 operator+(const U256 &o) const {
        U256 r; __uint128_t c = 0;
        for (int i = 0; i < 4; i++) {
            __uint128_t s = (__uint128_t)w[i] + o.w[i] + c;
            r.w[i] = (uint64_t)s; c = s >> 64;
        }
        return r;
    }
    U256 operator-(const U256 &o) const {
        U256 r; __uint128_t b = 0;
        for (int i = 0; i < 4; i++) {
            __uint128_t a = w[i], sub = (__uint128_t)o.w[i] + b;
            if (a >= sub) { r.w[i] = (uint64_t)(a - sub); b = 0; }
            else { r.w[i] = (uint64_t)((((__uint128_t)1 << 64) + a) - sub); b = 1; }
        }
        return r;
    }
    double approx_log2() const {
        for (int i = 3; i >= 0; i--) {
            if (w[i]) {
                int lz = __builtin_clzll(w[i]);
                int top = i * 64 + (63 - lz);
                double mant = (double)w[i] / (double)(1ULL << (63 - lz));
                if (i > 0 && (63 - lz) < 52) mant += (double)w[i - 1] / std::ldexp(1.0, 64 + (63 - lz));
                return top + std::log2(mant);
            }
        }
        return 0.0;
    }
};

/* Bounded constant-sum DP table: digits d_i in [0..cap], sum(d_i) == R */
struct CapCsTable {
    int L, cap, R;
    std::vector<U256> dp;
    CapCsTable(int L_, int cap_, int R_) : L(L_), cap(cap_), R(R_), dp((L_ + 1) * (R_ + 1)) {
        at(0, 0) = U256::from_u64(1);
        for (int i = 1; i <= L; i++) {
            U256 win = U256::from_u64(0);
            for (int s = 0; s <= R; s++) {
                win = win + at(i - 1, s);
                if (s > cap) win = win - at(i - 1, s - cap - 1);
                at(i, s) = win;
            }
        }
    }
    inline U256 &at(int i, int s) { return dp[i * (R + 1) + s]; }
    inline const U256 &at(int i, int s) const { return dp[i * (R + 1) + s]; }

    /* Unrank 128-bit digest directly into L digits in [0..cap] summing to R */
    inline void unrank(U256 r, uint16_t *out) const {
        int rem_s = R;
        for (int i = 0; i < L; i++) {
            int rem_L = L - 1 - i;
            int d_max = std::min(cap, rem_s);
            for (int d = 0; d <= d_max; d++) {
                const U256 &cnt = at(rem_L, rem_s - d);
                if (r >= cnt) r = r - cnt;
                else { out[i] = (uint16_t)d; rem_s -= d; break; }
            }
        }
    }
};

/* Self-test: Verify IV_g prefix-precomputed 2nd-block compression matches OpenSSL SHA256(ctx_64B || step_20B) bit-for-bit! */
static void selftest_iv_g_all_backends() {
    uint8_t acct[32]; for (int i = 0; i < 32; i++) acct[i] = (uint8_t)(i * 11 + 5);
    uint8_t ctx[64];
    build_context_block(0x4D544831u, 1u, acct, 0u, 0u, 42ULL, ctx);
    uint32_t iv_g[8];
    precompute_iv_g(ctx, iv_g);

    uint8_t full_msg[16][84];
    uint8_t ref[16][32];
    ChainJob128 jobs_ref[16];
    for (int i = 0; i < 16; i++) {
        std::memcpy(full_msg[i], ctx, 64);
        uint32_t cs = ((uint32_t)i << 16) | (uint32_t)(7 + i);
        store_be32(full_msg[i] + 64, cs);
        for (int k = 0; k < 16; k++) full_msg[i][68 + k] = (uint8_t)(i * 29 + k * 7 + 3);
        SHA256(full_msg[i], 84, ref[i]);

        jobs_ref[i].iv_g = iv_g;
        jobs_ref[i].chain_hi = ((uint32_t)i << 16);
        jobs_ref[i].cur_step = (uint32_t)(7 + i);
        jobs_ref[i].rem_steps = 1;
        for (int k = 0; k < 4; k++) jobs_ref[i].node_w[k] = load_be32(full_msg[i] + 68 + 4 * k);
        jobs_ref[i].orig_idx = (uint32_t)i;
    }

    auto verify_backend = [&](SimdBackend b, const char *label) {
        SimdBackend saved = g_active_backend;
        g_active_backend = b;
        ChainJob128 j[16];
        std::memcpy(j, jobs_ref, sizeof(j));
        eval_chains_iv_dispatch(j, 16);
        for (int i = 0; i < 16; i++) {
            int idx = (int)j[i].orig_idx;
            for (int k = 0; k < 4; k++) {
                if (j[i].node_w[k] != load_be32(ref[idx] + 4 * k)) {
                    std::fprintf(stderr, "FATAL: %s IV_g SHA-256 mismatch at lane %d word %d!\n", label, idx, k);
                    std::exit(1);
                }
            }
        }
        g_active_backend = saved;
        std::printf("[SELF-TEST] %-28s : BIT-EXACT vs OpenSSL SHA256(64B_ctx || 20B_step) (16/16)\n", label);
    };

    verify_backend(SimdBackend::SCALAR, "Scalar 1-way (IV_g)");
#ifdef __AVX2__
    verify_backend(SimdBackend::AVX2,   "AVX2 8-way (IV_g)");
#endif
#ifdef __AVX512F__
    verify_backend(SimdBackend::AVX512, "AVX-512 16-way (IV_g)");
#endif
#if defined(__SHA__) && defined(__SSE4_1__)
    verify_backend(SimdBackend::SHANI,  "SHA-NI 2-way (IV_g)");
#endif
}

struct Profile {
    const char *name;
    int L;
    int cap; /* max steps per chain: digits in [0..cap] */
    int R;   /* constant sum of verify steps */
    bool explicit_salt; /* true = +16B salt, false = implicit PK_{g+1} randomizer */
    int auth_bytes;
};

struct LaneState {
    uint8_t  account_pk[32];
    uint32_t lane_id;
    uint32_t rec_epoch;
    uint64_t gen;
    uint32_t pk_root[4]; /* 16 B current commitment (24 B mutable state = pk_root + gen) */
};

struct RotSig {
    uint64_t gen;
    uint64_t expiry_slot;
    uint32_t next_pk[4];
    uint32_t salt[4];
    uint32_t chains[32][4];
    uint8_t  msg[32];
};

static void derive_pk(const Profile &p, const uint8_t acct[32], uint32_t lane_id, uint32_t epoch, uint64_t gen,
                      uint32_t sk_out[32][4], uint32_t pk_out[4]) {
    uint8_t ctx[64];
    build_context_block(0x4D544831u, 1u, acct, lane_id, epoch, gen, ctx);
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
        jobs[i].iv_g = iv_g;
        jobs[i].chain_hi = (uint32_t)i << 16;
        jobs[i].cur_step = 0;
        jobs[i].rem_steps = (uint32_t)p.cap;
        jobs[i].orig_idx = (uint32_t)i;
    }
    eval_chains_iv_dispatch(jobs, p.L);
    uint8_t buf[32 * 16 + 64];
    std::memcpy(buf, ctx, 64);
    for (int i = 0; i < p.L; i++) {
        int idx = (int)jobs[i].orig_idx;
        for (int k = 0; k < 4; k++) store_be32(buf + 64 + (idx * 4 + k) * 4, jobs[i].node_w[k]);
    }
    uint8_t dig[32];
    hash_bytes_scalar(buf, 64 + (size_t)p.L * 16, dig);
    for (int k = 0; k < 4; k++) pk_out[k] = load_be32(dig + 4 * k);
}

static inline void encode_msg(const Profile &p, const CapCsTable &tbl,
                              const LaneState &st, const RotSig &sig, uint16_t digits[32]) {
    /* d = Trunc_128(SHA256(ctx_64B || PK_g || PK_{g+1} || [salt] || expiry || m)) */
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
    hash_bytes_scalar(buf, off, dig);
    tbl.unrank(U256::from_u128_bytes_be(dig), digits);
}

static void bench_profile(const Profile &p) {
    CapCsTable tbl(p.L, p.cap, p.R);
    if (!tbl.at(p.L, p.R).ge_2_128()) {
        std::fprintf(stderr, "FATAL: %s has < 128 bits (%.3f)!\n", p.name, tbl.at(p.L, p.R).approx_log2());
        std::exit(1);
    }

    uint8_t acct[32]; for (int i = 0; i < 32; i++) acct[i] = (uint8_t)(i * 7 + 1);
    uint32_t sk0[32][4], sk1[32][4], pk0[4], pk1[4];
    derive_pk(p, acct, 0, 0, 0, sk0, pk0);

    LaneState st0{};
    std::memcpy(st0.account_pk, acct, 32);
    st0.lane_id = 0; st0.rec_epoch = 0; st0.gen = 0;
    for (int k = 0; k < 4; k++) st0.pk_root[k] = pk0[k];

    RotSig sig{};
    sig.gen = 0; sig.expiry_slot = 5000;
    for (int k = 0; k < 4; k++) sig.salt[k] = 0xCAFE0000u + k;
    for (int i = 0; i < 32; i++) sig.msg[i] = (uint8_t)(i * 19 + 3);

    /* Sign + next-key renewal latency */
    std::vector<double> sign_us;
    for (int it = 0; it < 40; it++) {
        auto t0 = Clock::now();
        derive_pk(p, acct, 0, 0, 1, sk1, pk1);
        for (int k = 0; k < 4; k++) sig.next_pk[k] = pk1[k];
        uint16_t digits[32];
        encode_msg(p, tbl, st0, sig, digits);
        uint8_t ctx[64]; build_context_block(0x4D544831u, 1u, acct, 0, 0, 0, ctx);
        uint32_t iv_g[8]; precompute_iv_g(ctx, iv_g);
        ChainJob128 jobs[32];
        for (int i = 0; i < p.L; i++) {
            jobs[i].iv_g = iv_g;
            jobs[i].chain_hi = (uint32_t)i << 16;
            jobs[i].cur_step = 0;
            jobs[i].rem_steps = (uint32_t)(p.cap - digits[i]);
            for (int k = 0; k < 4; k++) jobs[i].node_w[k] = sk0[i][k];
            jobs[i].orig_idx = (uint32_t)i;
        }
        eval_chains_iv_dispatch(jobs, p.L);
        for (int i = 0; i < p.L; i++) {
            int idx = (int)jobs[i].orig_idx;
            for (int k = 0; k < 4; k++) sig.chains[idx][k] = jobs[i].node_w[k];
        }
        sign_us.push_back(ns_since(t0) / 1000.0);
    }
    std::sort(sign_us.begin(), sign_us.end());

    /* Verify function (includes IV_g precomputation + unranking + chains + pk_root check) */
    auto verify_one = [&](const LaneState &st, const RotSig &s) -> bool {
        if (s.gen != st.gen) return false;
        uint16_t digits[32];
        encode_msg(p, tbl, st, s, digits);
        uint8_t ctx[64];
        build_context_block(0x4D544831u, 1u, st.account_pk, st.lane_id, st.rec_epoch, st.gen, ctx);
        uint32_t iv_g[8];
        precompute_iv_g(ctx, iv_g);

        ChainJob128 jobs[32];
        for (int i = 0; i < p.L; i++) {
            jobs[i].iv_g = iv_g;
            jobs[i].chain_hi = (uint32_t)i << 16;
            jobs[i].cur_step = (uint32_t)(p.cap - digits[i]);
            jobs[i].rem_steps = (uint32_t)digits[i];
            for (int k = 0; k < 4; k++) jobs[i].node_w[k] = s.chains[i][k];
            jobs[i].orig_idx = (uint32_t)i;
        }
        eval_chains_iv_dispatch(jobs, p.L);

        uint8_t buf[32 * 16 + 64];
        std::memcpy(buf, ctx, 64);
        for (int i = 0; i < p.L; i++) {
            int idx = (int)jobs[i].orig_idx;
            for (int k = 0; k < 4; k++) store_be32(buf + 64 + (idx * 4 + k) * 4, jobs[i].node_w[k]);
        }
        uint8_t dig[32];
        hash_bytes_scalar(buf, 64 + (size_t)p.L * 16, dig);
        for (int k = 0; k < 4; k++) if (load_be32(dig + 4 * k) != st.pk_root[k]) return false;
        return true;
    };

    /* Correctness + negative tamper tests */
    if (!verify_one(st0, sig)) { std::fprintf(stderr, "FATAL: %s valid sig rejected!\n", p.name); std::exit(1); }
    RotSig bad = sig; bad.msg[0] ^= 1;
    if (verify_one(st0, bad)) { std::fprintf(stderr, "FATAL: %s tampered msg accepted!\n", p.name); std::exit(1); }
    bad = sig; bad.next_pk[0] ^= 1;
    if (verify_one(st0, bad)) { std::fprintf(stderr, "FATAL: %s tampered next_pk accepted!\n", p.name); std::exit(1); }

    /* 1. Isolated 1-core throughput (single tx at a time) */
    const int N_ISO = 400;
    auto ti0 = Clock::now();
    for (int i = 0; i < N_ISO; i++) {
        if (!verify_one(st0, sig)) std::exit(1);
    }
    double iso_s = ns_since(ti0) / 1e9;
    double iso_rate = N_ISO / iso_s;

    /* 2. Batched 1-core throughput (B=64 signatures packed into SIMD lanes) */
    constexpr int B = 64;
    std::vector<ChainJob128> jobs((size_t)B * p.L);
    std::vector<std::array<uint32_t, 8>> ivs(B);
    std::vector<std::array<uint8_t, 64>> ctxs(B);
    const int NB = (p.R > 400) ? 20 : 50;
    auto tb0 = Clock::now();
    for (int b = 0; b < NB; b++) {
        int jn = 0;
        for (int s = 0; s < B; s++) {
            uint16_t digits[32];
            encode_msg(p, tbl, st0, sig, digits);
            build_context_block(0x4D544831u, 1u, st0.account_pk, st0.lane_id, st0.rec_epoch, st0.gen, ctxs[s].data());
            precompute_iv_g(ctxs[s].data(), ivs[s].data());
            for (int i = 0; i < p.L; i++) {
                ChainJob128 &jb = jobs[jn++];
                jb.iv_g = ivs[s].data();
                jb.chain_hi = (uint32_t)i << 16;
                jb.cur_step = (uint32_t)(p.cap - digits[i]);
                jb.rem_steps = (uint32_t)digits[i];
                for (int k = 0; k < 4; k++) jb.node_w[k] = sig.chains[i][k];
                jb.orig_idx = (uint32_t)(s * p.L + i);
            }
        }
        std::sort(jobs.begin(), jobs.begin() + jn, [](const ChainJob128 &a, const ChainJob128 &b) {
            return a.rem_steps > b.rem_steps;
        });
        eval_chains_iv_dispatch(jobs.data(), jn);
        std::vector<uint8_t> all_buf((size_t)B * (64 + p.L * 16));
        for (int s = 0; s < B; s++) {
            std::memcpy(all_buf.data() + (size_t)s * (64 + p.L * 16), ctxs[s].data(), 64);
        }
        for (int j = 0; j < jn; j++) {
            uint32_t o = jobs[j].orig_idx;
            int s = (int)(o / (uint32_t)p.L);
            int i = (int)(o % (uint32_t)p.L);
            uint8_t *dst = all_buf.data() + (size_t)s * (64 + p.L * 16) + 64 + i * 16;
            for (int k = 0; k < 4; k++) store_be32(dst + 4 * k, jobs[j].node_w[k]);
        }
        for (int s = 0; s < B; s++) {
            uint8_t dig[32];
            hash_bytes_scalar(all_buf.data() + (size_t)s * (64 + p.L * 16), 64 + (size_t)p.L * 16, dig);
            if (load_be32(dig) != st0.pk_root[0]) {
                std::fprintf(stderr, "FATAL: %s batch verify mismatch at sig %d!\n", p.name, s);
                std::exit(1);
            }
        }
    }
    double batch_s = ns_since(tb0) / 1e9;
    double batch_rate = (NB * (double)B) / batch_s;

    std::printf("| %-24s | %3d B | %2d | %3d | %3d | %6.2fb | %4d | %6.1f us | %9.0f /c/s | %9.0f /c/s |\n",
                p.name, p.auth_bytes, p.L, p.cap, p.R, tbl.at(p.L, p.R).approx_log2(),
                p.L * p.cap, sign_us[sign_us.size()/2], iso_rate, batch_rate);
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--backend=shani") == 0)       g_active_backend = SimdBackend::SHANI;
        else if (std::strcmp(argv[i], "--backend=avx512") == 0) g_active_backend = SimdBackend::AVX512;
        else if (std::strcmp(argv[i], "--backend=avx2") == 0)   g_active_backend = SimdBackend::AVX2;
        else if (std::strcmp(argv[i], "--backend=scalar") == 0) g_active_backend = SimdBackend::SCALAR;
    }
    std::printf("=== Mithril RotWOTS-128 Benchmark (24 B State/Lane, Full IV_g Prefix, Zero Grinding) ===\n");
    std::printf("Active backend: %s\n\n", backend_name(g_active_backend));
    selftest_iv_g_all_backends();

    std::printf("\n| %-24s | %5s | %2s | %3s | %3s | %7s | %4s | %9s | %14s | %14s |\n",
                "Profile", "Auth", "L", "Cap", "Ver", "Bits", "KGen", "Sign+KGen", "Iso 1-core", "Batch 1-core");
    std::printf("|--------------------------|-------|----|-----|-----|---------|------|-----------|----------------|----------------|\n");

    bench_profile({"Compact-ExpSalt (L=22)",   22, 191, 583, true,  390});
    bench_profile({"Compact-ImpSalt (L=23)",   23, 191, 500, false, 390});
    bench_profile({"Balanced-ExpSalt (L=26)",  26, 127, 341, true,  454});
    bench_profile({"Fast-Cap28-ExpSalt (L=28)",28,  28, 334, true,  486});
    bench_profile({"Fast-Cap32-ExpSalt (L=28)",28,  32, 302, true,  486});
    bench_profile({"Fast-Cap63-ExpSalt (L=28)",28,  63, 279, true,  486});
    bench_profile({"Fast-Cap28-ImpSalt (L=29)",29,  28, 277, false, 486});
    bench_profile({"Fast-Cap63-ImpSalt (L=29)",29,  63, 255, false, 486});
    bench_profile({"PerfCtrl-Cap28-Exp (L=30)",30,  28, 245, true,  502});
    bench_profile({"PerfCtrl-Cap63-Exp (L=30)",30,  63, 234, true,  502});

    std::printf("\nALL IV_g PREFIX, TAMPER & 128-BIT CAPACITY GATES PASSED!\n");
    return 0;
}
