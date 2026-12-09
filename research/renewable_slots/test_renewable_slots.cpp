#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include "research/renewable_slots/mithril_renewable_slots.h"

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static void require(int ok, const char *label) {
    if (!ok) { fprintf(stderr, "FAIL: %s\n", label); exit(1); }
    printf("  [PASS] %s\n", label);
}

int main() {
    printf("=== Mithril Priority 2: Renewable Signing-Slot Architecture Verification ===\n");
    printf("  Persistent state per slot : 25 B commitment + 8 B generation = 33 B logical (sizeof=%zu B, ZERO chain endpoints!)\n",
           sizeof(mithril_slot_state_t));
    printf("  Wire signature size       : %zu B (54 frontier words = 1,350 B + 25 B next_commit + metadata; 178 perms/sig, 0 public masks!)\n",
           sizeof(mithril_slot_sig_t));

    rank_codec_t *codec = (rank_codec_t *)calloc(1, sizeof(rank_codec_t));
    rank_codec_init(codec, MITHRIL_A3B_DEPTH, MITHRIL_A3B_CAP, MITHRIL_A3B_K, MITHRIL_A3B_U, MITHRIL_A3B_RANK_BITS);

    uint8_t sk0[32], sk_rec[32], pub_seed[24], genesis[32], salt[32];
    for (int i = 0; i < 32; i++) {
        sk0[i] = (uint8_t)(0x11u + i * 3u);
        sk_rec[i] = (uint8_t)(0x99u ^ (i * 7u));
        genesis[i] = (uint8_t)(0xC0u + i);
        salt[i] = (uint8_t)(0x44u + i);
    }
    for (int i = 0; i < 24; i++) pub_seed[i] = (uint8_t)(0x5Bu + i);

    mithril_slot_account_t acct;
    slot_account_init(&acct, sk0, pub_seed, 4u); /* 4 independent signing slots */

    /* 1. Successor-key binding across 5 consecutive rotations on slot 0 + tamper rejection */
    mithril_slot_sig_t sig_gen0;
    for (int g = 0; g < 5; g++) {
        char tx[64];
        snprintf(tx, sizeof(tx), "TX-SLOT0-GEN%d", g);
        mithril_slot_sig_t sig;
        salt[0] = (uint8_t)g;
        slot_sign_tx(sk0, &acct, codec, genesis, 0u, 1000ULL + (uint64_t)g, salt, (const uint8_t *)tx, strlen(tx), &sig);
        if (g == 0) sig_gen0 = sig;

        /* Tamper 1 bit in next_commitment -> MUST reject (err=507) without mutating slot state! */
        mithril_slot_sig_t bad = sig;
        bad.next_commitment[7] ^= 0x01u;
        int berr = 0;
        require(!slot_verify_and_rotate(&acct, codec, genesis, 500ULL, (const uint8_t *)tx, strlen(tx), &bad, &berr) && berr == 507,
                g == 0 ? "1a. Tampered next_commitment rejected (err=507, state unchanged)" : "1a. Successor-key tamper rejected");

        int err = -1;
        int ok = slot_verify_and_rotate(&acct, codec, genesis, 500ULL, (const uint8_t *)tx, strlen(tx), &sig, &err);
        if (!ok || err != 0 || acct.slots[0].generation != (uint64_t)(g + 1)) {
            fprintf(stderr, "FAIL rotation g=%d ok=%d err=%d\n", g, ok, err);
            return 1;
        }
    }
    require(acct.slots[0].generation == 5ULL, "1b. 5 consecutive atomic successor-key rotations accepted on slot 0");

    /* 2. Independent concurrent slots: slots 1, 2, 3 still at generation 0 and rotate out-of-order! */
    uint16_t order[3] = { 3u, 1u, 2u };
    for (int i = 0; i < 3; i++) {
        uint16_t sid = order[i];
        char tx[64]; snprintf(tx, sizeof(tx), "TX-CONCURRENT-SLOT%u", sid);
        mithril_slot_sig_t sig;
        slot_sign_tx(sk0, &acct, codec, genesis, sid, 2000ULL, salt, (const uint8_t *)tx, strlen(tx), &sig);
        int err = -1;
        require(slot_verify_and_rotate(&acct, codec, genesis, 500ULL, (const uint8_t *)tx, strlen(tx), &sig, &err) && err == 0,
                "2. Independent out-of-order slot rotation accepted without affecting other slots");
    }
    require(acct.slots[0].generation == 5ULL && acct.slots[1].generation == 1ULL &&
            acct.slots[2].generation == 1ULL && acct.slots[3].generation == 1ULL,
            "2b. All 4 slots maintain independent generation counters");

    /* 3. Replay protection: replaying valid sig_gen0 after slot 0 rotated to gen 5 -> REJECTED (err=504) */
    {
        int err = 0;
        const char *tx0 = "TX-SLOT0-GEN0";
        require(!slot_verify_and_rotate(&acct, codec, genesis, 500ULL, (const uint8_t *)tx0, strlen(tx0), &sig_gen0, &err) && err == 504,
                "3. Replay of previously valid gen-0 signature rejected (err=504)");
    }

    /* 4. Expired-transaction retirement: valid signature on slot 1 with expiry_slot=600 checked at chain_slot=601 -> REJECTED (err=503) */
    {
        const char *tx_exp = "TX-EXPIRING-SLOT1";
        mithril_slot_sig_t sig_exp;
        slot_sign_tx(sk0, &acct, codec, genesis, 1u, 600ULL, salt, (const uint8_t *)tx_exp, strlen(tx_exp), &sig_exp);
        int err = 0;
        require(!slot_verify_and_rotate(&acct, codec, genesis, 601ULL, (const uint8_t *)tx_exp, strlen(tx_exp), &sig_exp, &err) && err == 503,
                "4. Expired transaction rejected at chain_slot > expiry_slot (err=503, state unchanged)");
        /* Same signature accepted at chain_slot == 600 */
        require(slot_verify_and_rotate(&acct, codec, genesis, 600ULL, (const uint8_t *)tx_exp, strlen(tx_exp), &sig_exp, &err) && err == 0,
                "4b. Same transaction accepted at chain_slot == expiry_slot");
    }

    /* 5. Recovery epoch invalidation: pre-sign on slot 2 & slot 3, then trigger recovery -> ALL pre-recovery sigs REJECTED (err=502)! */
    {
        const char *tx_pre = "TX-PRE-RECOVERY";
        mithril_slot_sig_t sig_pre2, sig_pre3;
        slot_sign_tx(sk0, &acct, codec, genesis, 2u, 5000ULL, salt, (const uint8_t *)tx_pre, strlen(tx_pre), &sig_pre2);
        slot_sign_tx(sk0, &acct, codec, genesis, 3u, 5000ULL, salt, (const uint8_t *)tx_pre, strlen(tx_pre), &sig_pre3);

        slot_account_recover(&acct, sk_rec);
        int e2 = 0, e3 = 0;
        require(!slot_verify_and_rotate(&acct, codec, genesis, 700ULL, (const uint8_t *)tx_pre, strlen(tx_pre), &sig_pre2, &e2) && e2 == 502,
                "5a. Pre-recovery signature on slot 2 invalidated after recovery epoch bump (err=502)");
        require(!slot_verify_and_rotate(&acct, codec, genesis, 700ULL, (const uint8_t *)tx_pre, strlen(tx_pre), &sig_pre3, &e3) && e3 == 502,
                "5b. Pre-recovery signature on slot 3 invalidated after recovery epoch bump (err=502)");

        /* Post-recovery signature with new_sk succeeds! */
        const char *tx_post = "TX-POST-RECOVERY";
        mithril_slot_sig_t sig_post;
        slot_sign_tx(sk_rec, &acct, codec, genesis, 2u, 5000ULL, salt, (const uint8_t *)tx_post, strlen(tx_post), &sig_post);
        int ep = -1;
        require(slot_verify_and_rotate(&acct, codec, genesis, 700ULL, (const uint8_t *)tx_post, strlen(tx_post), &sig_post, &ep) && ep == 0,
                "5c. Post-recovery signature with new key accepted & rotated");
    }

    /* Quick 1-core native CPU throughput check */
    const int N_BENCH = 200;
    double ts0 = now_ms();
    mithril_slot_sig_t bench_sig;
    const char *btx = "TX-BENCH-SLOT0";
    for (int i = 0; i < N_BENCH; i++) {
        slot_sign_tx(sk_rec, &acct, codec, genesis, 0u, 99999ULL, salt, (const uint8_t *)btx, strlen(btx), &bench_sig);
        int e = -1;
        if (!slot_verify_and_rotate(&acct, codec, genesis, 800ULL, (const uint8_t *)btx, strlen(btx), &bench_sig, &e) || e != 0) return 1;
    }
    double ts1 = now_ms();
    printf("  [PERF 1T devbox] %d full sign+verify+rotate cycles in %.2f ms (%.3f ms/cycle)\n",
           N_BENCH, ts1 - ts0, (ts1 - ts0) / N_BENCH);
    printf("ALL PRIORITY 2 RENEWABLE SIGNING-SLOT TESTS PASSED!\n");
    free(codec);
    return 0;
}
