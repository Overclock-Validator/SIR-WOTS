/*
 * Mithril Priority 3: Modular Configurable Hash-Based Signature & Proof-Binding Benchmark
 *
 * Supports configurable:
 *   - Node hash widths: 16, 20, 24, and 25 bytes
 *   - Message rank widths: 128, 164, 192, 256 bits
 *   - Chain counts & lengths (e.g., 64x15, 81x15, 128x15, 48x31)
 *   - Binary (arity=2) and Ternary (arity=3, strictly gated on 3*node_bytes + 14 <= 64
 *     so full domain-separated public addressing is ALWAYS preserved!)
 *   - Weighted constant-cost encodings (fixed-sum chain residuals + pruned endpoint trees)
 *   - Renewable signing slots vs immutable wallet Merkle trees
 *
 * Reports: signature size, persistent state, perms/sig, sigs per 262K STARK proof,
 * keygen, signing, native CPU verify (1T & MT, latency + sigs/s), and proof-binding
 * slice/channel complexity analysis.
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <chrono>
#include <algorithm>

#include "cuda/mithril_config.h"
#include "cuda/bf_arith.cuh"
#include "cuda/rs32_commit.cuh"
#include "cuda/rs32_stages345.cuh"
#include "cuda/mithril_a3b_binding.h"

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct SigProfile {
    const char *name;
    uint32_t node_bytes;     /* 16, 20, 24, or 25 */
    uint32_t rank_bits;      /* 128, 164, 192, 256 */
    uint32_t n_chains;       /* e.g. 64, 81, 128 */
    uint32_t chain_cap;      /* max steps per chain, e.g. 15 or 31 */
    uint32_t target_sum;     /* constant-cost sum of verification steps */
    uint32_t tree_arity;     /* 2 (binary) or 3 (ternary, only if 3*node_bytes + 14 <= 64) */
    uint32_t wallet_tree_h;  /* 0 = renewable slot, 15 = immutable 32K-leaf wallet tree */
};

/* Check whether a profile satisfies strict Grøstl-P512 direct addressing safety (>= 14 B public address) */
static bool profile_addressing_safe(const SigProfile &p, uint32_t *addr_bytes_out) {
    uint32_t payload = p.tree_arity * p.node_bytes;
    if (payload + 14u > 64u) {
        if (addr_bytes_out) *addr_bytes_out = (payload < 64u) ? (64u - payload) : 0u;
        return false;
    }
    if (addr_bytes_out) *addr_bytes_out = 64u - payload;
    return true;
}

/* Compute exact endpoint-tree internal node count for complete arity-ary tree of n_chains leaves */
static uint32_t tree_internal_nodes(uint32_t leaves, uint32_t arity) {
    uint32_t nodes = 0u, cur = leaves;
    while (cur > 1u) {
        cur = (cur + arity - 1u) / arity;
        nodes += cur;
    }
    return nodes;
}

/* Deterministic weighted constant-cost residual encoder (sum of residuals == target_sum, each in 0..chain_cap) */
static void encode_weighted_constant_cost(
    const uint8_t rank_bytes[32], uint32_t n_chains, uint32_t chain_cap, uint32_t target_sum,
    std::vector<uint8_t> &res_out
) {
    res_out.assign(n_chains, 0u);
    uint8_t xof[256];
    a3b_shake256_xof(rank_bytes, 32, xof, sizeof(xof));
    uint32_t sum = 0u;
    for (uint32_t i = 0; i < n_chains; i++) {
        uint8_t v = xof[i % sizeof(xof)] % (uint8_t)(chain_cap + 1u);
        res_out[i] = v;
        sum += v;
    }
    /* Adjust deterministically to exact constant-cost target_sum */
    uint32_t idx = 0u;
    while (sum > target_sum) {
        if (res_out[idx] > 0u) { res_out[idx]--; sum--; }
        idx = (idx + 1u) % n_chains;
    }
    while (sum < target_sum) {
        if (res_out[idx] < chain_cap) { res_out[idx]++; sum++; }
        idx = (idx + 1u) % n_chains;
    }
}

/* Direct 0-mask Grøstl-P512 unary step for configurable node_bytes (16..25) */
static inline void cfg_hash_unary(
    uint32_t nb, const uint8_t seed[24], uint32_t chain_idx, uint32_t step,
    const uint8_t *in_node, uint8_t *out_node
) {
    uint8_t blk[64], y[64];
    memset(blk, 0, 64);
    memcpy(blk, in_node, nb);
    blk[25] = 1u; blk[26] = (uint8_t)nb; blk[27] = 4u;
    memcpy(blk + 29, seed, 24);
    a3b_put_be32(blk + 57, chain_idx);
    blk[62] = (uint8_t)step;
    blk[63] = 0x02u;
    a3b_grostl_p512_mmo_fast(blk, y);
    memcpy(out_node, y, nb);
}

/* Direct 0-mask Grøstl-P512 k-to-1 tree compression (arity = 2 or 3, strictly >= 14 B public address!) */
static inline void cfg_hash_tree_node(
    uint32_t nb, uint32_t arity, const uint8_t seed[24], uint32_t ordinal,
    const uint8_t *children, uint8_t *out_node
) {
    uint8_t blk[64], y[64];
    memset(blk, 0, 64);
    uint32_t payload = arity * nb;
    memcpy(blk, children, payload);
    uint32_t ns_len = 64u - payload - 3u;
    if (ns_len > 24u) ns_len = 24u;
    memcpy(blk + payload, seed, ns_len);
    uint32_t tail = (ordinal << 2) | (arity == 3u ? 3u : 1u);
    blk[61] = (uint8_t)((tail >> 16) & 0xFFu);
    blk[62] = (uint8_t)((tail >> 8)  & 0xFFu);
    blk[63] = (uint8_t)(tail         & 0xFFu);
    a3b_grostl_p512_mmo_fast(blk, y);
    memcpy(out_node, y, nb);
}

static void run_profile_bench(const SigProfile &p, int hw_threads) {
    uint32_t addr_bytes = 0;
    if (!profile_addressing_safe(p, &addr_bytes)) {
        printf("| %-24s | REJECTED (insecure addressing: only %u B < 14 B for arity=%u, nb=%u B) |\n",
               p.name, addr_bytes, p.tree_arity, p.node_bytes);
        return;
    }

    const uint32_t nb = p.node_bytes;
    const uint32_t ep_nodes = tree_internal_nodes(p.n_chains, p.tree_arity);
    const uint32_t total_perms = p.target_sum + ep_nodes + p.wallet_tree_h;
    const uint32_t sigs_per_262k = 262144u / total_perms;
    /* Wire auth: n_chains frontier words (worst-case unpruned WOTS) + wallet path + 57 B slot/meta + next_commit if renewable */
    const uint32_t meta_bytes = (p.wallet_tree_h == 0u) ? (57u + nb) : 86u;
    const uint32_t wire_sig_bytes = p.n_chains * nb + p.wallet_tree_h * nb + meta_bytes;
    const uint32_t persist_slot_bytes = (p.wallet_tree_h == 0u) ? (nb + 8u) : (24u + nb);
    /* Proof-binding channels: 16B nodes fit in ONE 128-bit bf128_t slice; >16B require split slices! */
    const uint32_t slices_per_node = (nb <= 16u) ? 1u : 2u;

    uint8_t sk[32], seed[24];
    for (int i = 0; i < 32; i++) sk[i] = (uint8_t)(0x21u + i);
    for (int i = 0; i < 24; i++) seed[i] = (uint8_t)(0x5Au + i);

    /* 1. Keygen benchmark (1 OTS key = n_chains * chain_cap + ep_nodes perms) */
    const int N_KG = 20;
    std::vector<uint8_t> endpoints(p.n_chains * nb);
    std::vector<uint8_t> root(nb);
    double t_kg0 = now_ms();
    for (int it = 0; it < N_KG; it++) {
        for (uint32_t ci = 0; ci < p.n_chains; ci++) {
            uint8_t cur[32], nxt[32];
            a3d_derive_chain_start(sk, seed, (uint32_t)it, ci, cur);
            for (uint32_t st = 0; st < p.chain_cap; st++) {
                cfg_hash_unary(nb, seed, ci, st, cur, nxt);
                memcpy(cur, nxt, nb);
            }
            memcpy(endpoints.data() + ci * nb, cur, nb);
        }
        std::vector<uint8_t> cur_lvl = endpoints;
        uint32_t cur_w = p.n_chains, ord = 1u;
        while (cur_w > 1u) {
            uint32_t nxt_w = (cur_w + p.tree_arity - 1u) / p.tree_arity;
            std::vector<uint8_t> nxt_lvl(nxt_w * nb);
            for (uint32_t i = 0; i < nxt_w; i++) {
                uint8_t ch[3 * 32] = {0};
                for (uint32_t k = 0; k < p.tree_arity; k++) {
                    uint32_t src = i * p.tree_arity + k;
                    if (src < cur_w) memcpy(ch + k * nb, cur_lvl.data() + src * nb, nb);
                }
                cfg_hash_tree_node(nb, p.tree_arity, seed, ord++, ch, nxt_lvl.data() + i * nb);
            }
            cur_lvl.swap(nxt_lvl);
            cur_w = nxt_w;
        }
        if (it == 0) memcpy(root.data(), cur_lvl.data(), nb);
    }
    double kg_ms = (now_ms() - t_kg0) / (double)N_KG;

    /* 2. Signing benchmark (derive chain starts + advance to frontier) */
    const int N_SIGN = 40;
    std::vector<uint8_t> frontier(p.n_chains * nb);
    std::vector<uint8_t> residuals;
    uint8_t rank_seed[32] = {0x77};
    encode_weighted_constant_cost(rank_seed, p.n_chains, p.chain_cap, p.target_sum, residuals);
    double t_sg0 = now_ms();
    for (int it = 0; it < N_SIGN; it++) {
        for (uint32_t ci = 0; ci < p.n_chains; ci++) {
            uint8_t cur[32], nxt[32];
            a3d_derive_chain_start(sk, seed, 0u, ci, cur);
            uint32_t start_st = p.chain_cap - (uint32_t)residuals[ci];
            for (uint32_t st = 0; st < start_st; st++) {
                cfg_hash_unary(nb, seed, ci, st, cur, nxt);
                memcpy(cur, nxt, nb);
            }
            memcpy(frontier.data() + ci * nb, cur, nb);
        }
    }
    double sg_ms = (now_ms() - t_sg0) / (double)N_SIGN;

    /* 3. Native CPU Verification benchmark (1T & MT) */
    const int N_VER = 400;
    auto verify_one = [&](uint8_t *out_root) {
        std::vector<uint8_t> eps(p.n_chains * nb);
        for (uint32_t ci = 0; ci < p.n_chains; ci++) {
            uint8_t cur[32], nxt[32];
            memcpy(cur, frontier.data() + ci * nb, nb);
            uint32_t start_st = p.chain_cap - (uint32_t)residuals[ci];
            for (uint32_t st = start_st; st < p.chain_cap; st++) {
                cfg_hash_unary(nb, seed, ci, st, cur, nxt);
                memcpy(cur, nxt, nb);
            }
            memcpy(eps.data() + ci * nb, cur, nb);
        }
        std::vector<uint8_t> cur_lvl = eps;
        uint32_t cur_w = p.n_chains, ord = 1u;
        while (cur_w > 1u) {
            uint32_t nxt_w = (cur_w + p.tree_arity - 1u) / p.tree_arity;
            std::vector<uint8_t> nxt_lvl(nxt_w * nb);
            for (uint32_t i = 0; i < nxt_w; i++) {
                uint8_t ch[3 * 32] = {0};
                for (uint32_t k = 0; k < p.tree_arity; k++) {
                    uint32_t src = i * p.tree_arity + k;
                    if (src < cur_w) memcpy(ch + k * nb, cur_lvl.data() + src * nb, nb);
                }
                cfg_hash_tree_node(nb, p.tree_arity, seed, ord++, ch, nxt_lvl.data() + i * nb);
            }
            cur_lvl.swap(nxt_lvl);
            cur_w = nxt_w;
        }
        /* Wallet tree path if immutable */
        uint8_t wcur[32], wnxt[32];
        memcpy(wcur, cur_lvl.data(), nb);
        for (uint32_t h = 0; h < p.wallet_tree_h; h++) {
            uint8_t pair[64] = {0};
            memcpy(pair, wcur, nb);
            cfg_hash_tree_node(nb, 2u, seed, 1000u + h, pair, wnxt);
            memcpy(wcur, wnxt, nb);
        }
        memcpy(out_root, wcur, nb);
    };

    uint8_t check_root[32];
    verify_one(check_root);
    if (p.wallet_tree_h == 0u && memcmp(check_root, root.data(), nb) != 0) {
        fprintf(stderr, "FATAL verify mismatch for profile %s!\n", p.name);
        exit(1);
    }

    double tv1_0 = now_ms();
    for (int i = 0; i < N_VER; i++) verify_one(check_root);
    double v1_ms = (now_ms() - tv1_0) / (double)N_VER;

    double tvm_0 = now_ms();
    std::vector<std::thread> ths;
    for (int t = 0; t < hw_threads; t++) {
        int b = (N_VER * t) / hw_threads, e = (N_VER * (t + 1)) / hw_threads;
        ths.emplace_back([&, b, e]() {
            uint8_t tmp[32];
            for (int i = b; i < e; i++) verify_one(tmp);
        });
    }
    for (auto &th : ths) th.join();
    double vm_ms = (now_ms() - tvm_0) / (double)N_VER;

    printf("| %-24s | %2uB | %3ub | %2ux%2u a=%u | %2uB | %4u B | %2u B | %3u | %4u | %5.2f ms | %5.2f ms | %5.3f ms (%5.1fK/s) | %5.3f ms (%5.1fK/s) | %u sl/nd |\n",
           p.name, nb, p.rank_bits, p.n_chains, p.chain_cap, p.tree_arity, addr_bytes,
           wire_sig_bytes, persist_slot_bytes, total_perms, sigs_per_262k,
           kg_ms, sg_ms, v1_ms, 1.0 / v1_ms, vm_ms, 1.0 / vm_ms, slices_per_node);
}

int main() {
    a3b_init_grostl_T();
    int hw = (int)std::thread::hardware_concurrency();
    if (hw < 1) hw = 1;
    if (hw > 8) hw = 8;

    printf("=== Mithril Priority 3: Modular Configurable Signature & Proof-Binding Benchmark ===\n");
    printf("Hardware: x86_64 CPU (devbox, workers: 1T vs %dT) | Primitive: Grøstl-P512 Direct (0 public masks)\n\n", hw);
    printf("| Profile                  |  nb | rank | chains    | adr | WireSig| State| Prm | /262K| Keygen   | Sign     | Verify 1T (sigs/s)  | Verify %dT (sigs/s)  | Binding |\n", hw);
    printf("|--------------------------|----:|-----:|-----------|----:|-------:|-----:|----:|-----:|---------:|---------:|---------------------|---------------------|---------|\n");

    const SigProfile profiles[] = {
        /* 1. Experimental controls (25B nodes) */
        { "A3D-25B-ImmTree (ctrl)",   25, 164, 128, 15, 125, 2, 15 },
        { "A3D-25B-Slot (ctrl)",      25, 164, 128, 15, 125, 2,  0 },
        /* 2. Narrower node widths on renewable slots (binary, safe >= 16B addr) */
        { "Slot-24B-64c-Bin",         24, 192,  64, 15, 192, 2,  0 },
        { "Slot-20B-64c-Bin",         20, 192,  64, 15, 192, 2,  0 },
        { "Slot-16B-64c-Bin",         16, 192,  64, 15, 192, 2,  0 },
        { "Slot-16B-48c-w32-Bin",     16, 192,  48, 31, 288, 2,  0 },
        /* 3. Compact 16B Ternary (3*16=48B -> 16B = 128-bit direct public address: SAFE!) */
        { "Slot-16B-81c-Ternary",     16, 256,  81, 15, 240, 3,  0 },
        { "Slot-16B-27c-w32-Tern",    16, 128,  27, 31, 192, 3,  0 },
        /* 4. Safety gate test: 20B/25B Ternary MUST BE REJECTED (3*20=60B -> only 4B addr < 14B!) */
        { "UNSAFE-20B-Ternary",       20, 192,  81, 15, 240, 3,  0 },
        { "UNSAFE-25B-Ternary",       25, 164,  81, 15, 240, 3,  0 },
    };

    for (const auto &p : profiles) run_profile_bench(p, hw);
    printf("\nProof-Binding Insight: 16B nodes fit in a SINGLE 128-bit bf128_t slice (1 sl/nd vs 2 sl/nd for 20-25B),\n");
    printf("halving per-edge linear equations and simplifying both GPU Stage 3A/4 and CPU public-weight compilation.\n");
    return 0;
}
