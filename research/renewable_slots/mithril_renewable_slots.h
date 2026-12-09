#ifndef MITHRIL_RENEWABLE_SLOTS_H
#define MITHRIL_RENEWABLE_SLOTS_H

/*
 * Mithril Priority 2: Renewable Signing-Slot Architecture (Experimental Control)
 *
 * Adapts A3 Direct (25-byte nodes, 0 public Grøstl masks, experimental control)
 * to support independently rotating one-time public-key commitments instead of
 * an immutable 15-level wallet Merkle tree.
 *
 * On-chain persistent state per slot:
 *   - current_commitment[25] (25 bytes: endpoint-tree root of active OTS key)
 *   - generation (uint64_t, 8 bytes: monotonic rotation counter)
 *   Total = 33 bytes/slot (ZERO individual hash-chain endpoints stored!).
 *
 * Security properties enforced:
 *   1. Successor-key binding (next_commitment[25] cryptographically bound in rank)
 *   2. Independent concurrent slots (slot_id = 0..n_slots-1 rotate independently)
 *   3. Replay protection (strict generation equality + atomic increment on accept)
 *   4. Expired-transaction retirement (expiry_slot bound in rank & checked against chain_slot)
 *   5. Recovery epoch invalidation (recovery_epoch bound in rank & key derivation; bumping
 *      recovery_epoch invalidates all pre-recovery in-flight signatures across all slots)
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include "cuda/mithril_config.h"
#include "cuda/bf_arith.cuh"
#include "cuda/rs32_commit.cuh"
#include "cuda/rs32_stages345.cuh"
#include "cuda/mithril_a3b_binding.h"

#define MITHRIL_SLOT_MAX_SLOTS      16u
#define MITHRIL_SLOT_NODE_BYTES     25u
#define MITHRIL_SLOT_FRONTIER_WORDS 54u
#define MITHRIL_SLOT_BODY_BYTES     (MITHRIL_SLOT_FRONTIER_WORDS * MITHRIL_SLOT_NODE_BYTES) /* 1,350 B */
#define MITHRIL_SLOT_PERMS_PER_SIG  178u /* 125 unary + 53 binary endpoint-tree perms (0 wallet-tree perms!) */

/* Minimal persistent per-slot state (33 B logical: ONLY commitment + generation, NO chain endpoints!) */
typedef struct {
    uint8_t  current_commitment[MITHRIL_SLOT_NODE_BYTES];
    uint64_t generation;
} mithril_slot_state_t;

typedef struct {
    uint8_t              account_id[32];
    uint8_t              pub_seed[24];
    uint32_t             recovery_epoch;
    uint16_t             n_slots;
    mithril_slot_state_t slots[MITHRIL_SLOT_MAX_SLOTS];
} mithril_slot_account_t;

/* Self-contained wire signature for a renewable signing slot (1,429 B total vs 1,811 B immutable tree!) */
typedef struct {
    uint8_t  selector;           /* 0x35 = A3 Direct Renewable Slot (experimental control) */
    uint16_t slot_id;
    uint32_t recovery_epoch;
    uint64_t generation;
    uint64_t expiry_slot;
    uint8_t  next_commitment[MITHRIL_SLOT_NODE_BYTES]; /* 25 B successor OTS root */
    uint8_t  salt[32];                                 /* 32 B per-tx rank salt */
    uint8_t  frontier[MITHRIL_SLOT_BODY_BYTES];        /* 1,350 B (54 x 25 B) pruned frontier */
} mithril_slot_sig_t;

static inline void slot_put_be64(uint8_t p[8], uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> ((7 - i) * 8)) & 0xFFu);
}

static inline void slot_put_be16(uint8_t p[2], uint16_t v) {
    p[0] = (uint8_t)(v >> 8);
    p[1] = (uint8_t)(v & 0xFFu);
}

/* Derive unique 24-byte effective seed for (pub_seed, recovery_epoch, slot_id, generation) */
static inline void slot_derive_key_seed(
    const uint8_t pub_seed[24], uint32_t rec_epoch, uint16_t slot_id, uint64_t gen,
    uint8_t eff_seed_out[24]
) {
    uint8_t msg[59], dig[32];
    memcpy(msg, "MITHRIL-SLOT-SEED-V1", 20);
    memcpy(msg + 20, pub_seed, 24);
    a3b_put_be32(msg + 44, rec_epoch);
    slot_put_be16(msg + 48, slot_id);
    slot_put_be64(msg + 50, gen);
    msg[58] = 0x35u;
    a3b_sha256(msg, sizeof(msg), dig);
    memcpy(eff_seed_out, dig, 24);
}

/* Derive private chain start for (sk, pub_seed, rec_epoch, slot_id, gen, chain_idx) */
static inline void slot_derive_chain_start(
    const uint8_t sk[32], const uint8_t pub_seed[24],
    uint32_t rec_epoch, uint16_t slot_id, uint64_t gen, uint32_t chain_idx,
    uint8_t start_out[25]
) {
    uint8_t msg[60], mac[32];
    memcpy(msg, "MITHRIL-SLOT-SK-V1", 18);
    memcpy(msg + 18, pub_seed, 24);
    a3b_put_be32(msg + 42, rec_epoch);
    slot_put_be16(msg + 46, slot_id);
    slot_put_be64(msg + 48, gen);
    a3b_put_be32(msg + 56, chain_idx);
    a3b_hmac_sha256(sk, msg, sizeof(msg), mac);
    memcpy(start_out, mac, 25);
}

/* Derive 164-bit A3 message rank binding genesis, account, slot state, successor commitment, expiry & tx */
static inline u256_t slot_derive_tx_rank(
    const uint8_t genesis[32], const uint8_t account_id[32], const uint8_t pub_seed[24],
    uint32_t rec_epoch, uint16_t slot_id, uint64_t gen,
    const uint8_t cur_commit[25], const uint8_t next_commit[25],
    uint64_t expiry_slot, const uint8_t salt[32],
    const uint8_t *tx_msg, size_t tx_len
) {
    size_t total = 20u + 32u + 32u + 24u + 4u + 2u + 8u + 25u + 25u + 8u + 32u + 4u + tx_len;
    uint8_t stack_buf[512];
    uint8_t *buf = (total <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(total);
    size_t pos = 0;
    memcpy(buf + pos, "MITHRIL-SLOT-RANK-V1", 20); pos += 20;
    memcpy(buf + pos, genesis, 32);               pos += 32;
    memcpy(buf + pos, account_id, 32);            pos += 32;
    memcpy(buf + pos, pub_seed, 24);              pos += 24;
    a3b_put_be32(buf + pos, rec_epoch);           pos += 4;
    slot_put_be16(buf + pos, slot_id);            pos += 2;
    slot_put_be64(buf + pos, gen);                pos += 8;
    memcpy(buf + pos, cur_commit, 25);            pos += 25;
    memcpy(buf + pos, next_commit, 25);           pos += 25;
    slot_put_be64(buf + pos, expiry_slot);        pos += 8;
    memcpy(buf + pos, salt, 32);                  pos += 32;
    a3b_put_be32(buf + pos, (uint32_t)tx_len);    pos += 4;
    if (tx_len > 0) { memcpy(buf + pos, tx_msg, tx_len); pos += tx_len; }
    uint8_t xof[32];
    a3b_shake256_xof(buf, pos, xof, 32);
    if (buf != stack_buf) free(buf);
    return u256_from_msb_bits(xof, MITHRIL_A3B_RANK_BITS);
}

/* Compute one-time endpoint-tree commitment (25 B) for (sk, pub_seed, rec_epoch, slot_id, gen).
 * Reuses exact A3 Direct 0-mask addressing (a3d_hash_chain_step / a3d_hash_node_2to1) with eff_seed! */
static void slot_compute_ots_commitment(
    const uint8_t sk[32], const uint8_t pub_seed[24],
    uint32_t rec_epoch, uint16_t slot_id, uint64_t gen,
    uint8_t commit_out[25]
) {
    a3b_init_grostl_T();
    uint8_t eff_seed[24];
    slot_derive_key_seed(pub_seed, rec_epoch, slot_id, gen, eff_seed);
    uint8_t layer[128][25];
    for (int ci = 0; ci < 128; ci++) {
        uint8_t cur[25], nxt[25];
        slot_derive_chain_start(sk, pub_seed, rec_epoch, slot_id, gen, (uint32_t)ci, cur);
        for (int st = 0; st < 15; st++) {
            a3d_hash_chain_step(eff_seed, 0u, (uint32_t)ci, (uint16_t)st, cur, nxt, NULL);
            memcpy(cur, nxt, 25);
        }
        memcpy(layer[ci], cur, 25);
    }
    int cur_w = 128;
    for (int h = 1; h <= (int)MITHRIL_A3B_DEPTH; h++) {
        for (int i = 0; i < cur_w / 2; i++) {
            uint8_t p[25];
            a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, eff_seed, 0u, (uint32_t)i, (uint16_t)h,
                               layer[2 * i], layer[2 * i + 1], p, NULL);
            memcpy(layer[i], p, 25);
        }
        cur_w /= 2;
    }
    memcpy(commit_out, layer[0], 25);
}

/* Initialize a multi-slot account (stores ONLY commitment + generation per slot!) */
static void slot_account_init(
    mithril_slot_account_t *acct, const uint8_t sk[32], const uint8_t pub_seed[24], uint16_t n_slots
) {
    memset(acct, 0, sizeof(*acct));
    memcpy(acct->pub_seed, pub_seed, 24);
    acct->recovery_epoch = 0u;
    acct->n_slots = (n_slots > MITHRIL_SLOT_MAX_SLOTS) ? MITHRIL_SLOT_MAX_SLOTS : n_slots;
    for (uint16_t s = 0; s < acct->n_slots; s++) {
        slot_compute_ots_commitment(sk, pub_seed, 0u, s, 0ULL, acct->slots[s].current_commitment);
        acct->slots[s].generation = 0ULL;
    }
    /* Account ID commits to pub_seed + initial slot commitments */
    uint8_t buf[20 + 24 + 2 + MITHRIL_SLOT_MAX_SLOTS * 25];
    size_t pos = 0;
    memcpy(buf + pos, "MITHRIL-SLOT-ACCT-V1", 20); pos += 20;
    memcpy(buf + pos, pub_seed, 24);               pos += 24;
    slot_put_be16(buf + pos, acct->n_slots);       pos += 2;
    for (uint16_t s = 0; s < acct->n_slots; s++) {
        memcpy(buf + pos, acct->slots[s].current_commitment, 25);
        pos += 25;
    }
    a3b_sha256(buf, pos, acct->account_id);
}

/* Recovery epoch rotation: increments recovery_epoch and installs fresh commitments for all slots,
 * atomically invalidating all outstanding pre-recovery signatures across all slots! */
static void slot_account_recover(mithril_slot_account_t *acct, const uint8_t new_sk[32]) {
    acct->recovery_epoch++;
    for (uint16_t s = 0; s < acct->n_slots; s++) {
        acct->slots[s].generation = 0ULL;
        slot_compute_ots_commitment(new_sk, acct->pub_seed, acct->recovery_epoch, s, 0ULL,
                                    acct->slots[s].current_commitment);
    }
}

static void slot_sign_rec(
    const uint8_t sk[32], const uint8_t pub_seed[24], const uint8_t eff_seed[24],
    uint32_t rec_epoch, uint16_t slot_id, uint64_t gen,
    int d, int idx, const uint8_t residuals[128],
    uint8_t *frontier_out, uint32_t *fpos, uint8_t out_word[25]
) {
    if (d == 0) {
        uint8_t cur[25], nxt[25];
        slot_derive_chain_start(sk, pub_seed, rec_epoch, slot_id, gen, (uint32_t)idx, cur);
        int start_step = 15 - (int)residuals[idx];
        for (int st = 0; st < start_step; st++) {
            a3d_hash_chain_step(eff_seed, 0u, (uint32_t)idx, (uint16_t)st, cur, nxt, NULL);
            memcpy(cur, nxt, 25);
        }
        memcpy(frontier_out + (size_t)(*fpos) * 25u, cur, 25);
        (*fpos)++;
        for (int st = start_step; st < 15; st++) {
            a3d_hash_chain_step(eff_seed, 0u, (uint32_t)idx, (uint16_t)st, cur, nxt, NULL);
            memcpy(cur, nxt, 25);
        }
        memcpy(out_word, cur, 25);
        return;
    }
    int leaf_start = idx << d, leaf_end = (idx + 1) << d;
    int any = 0;
    for (int ci = leaf_start; ci < leaf_end; ci++) if (residuals[ci] > 0) { any = 1; break; }
    if (!any) {
        uint8_t layer[128][25];
        for (int ci = leaf_start; ci < leaf_end; ci++) {
            uint8_t cur[25], nxt[25];
            slot_derive_chain_start(sk, pub_seed, rec_epoch, slot_id, gen, (uint32_t)ci, cur);
            for (int st = 0; st < 15; st++) {
                a3d_hash_chain_step(eff_seed, 0u, (uint32_t)ci, (uint16_t)st, cur, nxt, NULL);
                memcpy(cur, nxt, 25);
            }
            memcpy(layer[ci - leaf_start], cur, 25);
        }
        int cur_w = 1 << d;
        for (int h = 1; h <= d; h++) {
            for (int i = 0; i < cur_w / 2; i++) {
                uint8_t p[25];
                a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, eff_seed, 0u, (uint32_t)((idx << (d - h)) + i),
                                   (uint16_t)h, layer[2 * i], layer[2 * i + 1], p, NULL);
                memcpy(layer[i], p, 25);
            }
            cur_w /= 2;
        }
        memcpy(out_word, layer[0], 25);
        memcpy(frontier_out + (size_t)(*fpos) * 25u, out_word, 25);
        (*fpos)++;
        return;
    }
    uint8_t lv[25], rv[25];
    slot_sign_rec(sk, pub_seed, eff_seed, rec_epoch, slot_id, gen, d - 1, 2 * idx,     residuals, frontier_out, fpos, lv);
    slot_sign_rec(sk, pub_seed, eff_seed, rec_epoch, slot_id, gen, d - 1, 2 * idx + 1, residuals, frontier_out, fpos, rv);
    a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, eff_seed, 0u, (uint32_t)idx, (uint16_t)d, lv, rv, out_word, NULL);
}

/* Sign a transaction on slot_id at generation `gen`, atomically binding next_commitment (gen + 1) & expiry_slot! */
static void slot_sign_tx(
    const uint8_t sk[32], const mithril_slot_account_t *acct, const rank_codec_t *codec,
    const uint8_t genesis[32], uint16_t slot_id, uint64_t expiry_slot,
    const uint8_t salt[32], const uint8_t *tx_msg, size_t tx_len,
    mithril_slot_sig_t *sig_out
) {
    uint64_t gen = acct->slots[slot_id].generation;
    uint32_t rec = acct->recovery_epoch;
    memset(sig_out, 0, sizeof(*sig_out));
    sig_out->selector       = 0x35u;
    sig_out->slot_id        = slot_id;
    sig_out->recovery_epoch = rec;
    sig_out->generation     = gen;
    sig_out->expiry_slot    = expiry_slot;
    memcpy(sig_out->salt, salt, 32);

    /* Compute successor commitment for (rec, slot_id, gen + 1) */
    slot_compute_ots_commitment(sk, acct->pub_seed, rec, slot_id, gen + 1ULL, sig_out->next_commitment);

    u256_t rank = slot_derive_tx_rank(
        genesis, acct->account_id, acct->pub_seed, rec, slot_id, gen,
        acct->slots[slot_id].current_commitment, sig_out->next_commitment,
        expiry_slot, salt, tx_msg, tx_len);
    uint8_t residuals[128];
    rank_codec_decode(codec, rank, residuals);

    uint8_t eff_seed[24];
    slot_derive_key_seed(acct->pub_seed, rec, slot_id, gen, eff_seed);
    uint32_t fpos = 0u;
    uint8_t ep_root[25];
    slot_sign_rec(sk, acct->pub_seed, eff_seed, rec, slot_id, gen,
                  MITHRIL_A3B_DEPTH, 0, residuals, sig_out->frontier, &fpos, ep_root);
}

static void slot_verify_rec(
    const uint8_t eff_seed[24], int d, int idx, const uint8_t residuals[128],
    const uint8_t *frontier, uint32_t *fpos, uint8_t out_word[25]
) {
    if (d == 0) {
        uint8_t cur[25], nxt[25];
        memcpy(cur, frontier + (size_t)(*fpos) * 25u, 25);
        (*fpos)++;
        int start_step = 15 - (int)residuals[idx];
        for (int st = start_step; st < 15; st++) {
            a3d_hash_chain_step(eff_seed, 0u, (uint32_t)idx, (uint16_t)st, cur, nxt, NULL);
            memcpy(cur, nxt, 25);
        }
        memcpy(out_word, cur, 25);
        return;
    }
    int leaf_start = idx << d, leaf_end = (idx + 1) << d;
    int any = 0;
    for (int ci = leaf_start; ci < leaf_end; ci++) if (residuals[ci] > 0) { any = 1; break; }
    if (!any) {
        memcpy(out_word, frontier + (size_t)(*fpos) * 25u, 25);
        (*fpos)++;
        return;
    }
    uint8_t lv[25], rv[25];
    slot_verify_rec(eff_seed, d - 1, 2 * idx,     residuals, frontier, fpos, lv);
    slot_verify_rec(eff_seed, d - 1, 2 * idx + 1, residuals, frontier, fpos, rv);
    a3d_hash_node_2to1(MITHRIL_A3B_ROLE_ENDPOINT, eff_seed, 0u, (uint32_t)idx, (uint16_t)d, lv, rv, out_word, NULL);
}

/* Verify and atomically rotate slot state on acceptance.
 * Error codes:
 *   0   = ACCEPTED (slot rotated to next_commitment, generation += 1)
 *   501 = bad selector or slot_id out of range
 *   502 = recovery_epoch mismatch (invalidated by recovery!)
 *   503 = transaction expired (current_chain_slot > expiry_slot)
 *   504 = replay / stale generation (sig.generation != slot.generation)
 *   505 = invalid successor commitment (zero or identical to current)
 *   506 = rank decode failed
 *   507 = cryptographic commitment mismatch (invalid sig or tampered next_commitment/tx/expiry) */
static int slot_verify_and_rotate(
    mithril_slot_account_t *acct, const rank_codec_t *codec,
    const uint8_t genesis[32], uint64_t current_chain_slot,
    const uint8_t *tx_msg, size_t tx_len,
    const mithril_slot_sig_t *sig, int *err_out
) {
    if (!acct || !sig || sig->selector != 0x35u || sig->slot_id >= acct->n_slots) {
        if (err_out) *err_out = 501;
        return 0;
    }
    if (sig->recovery_epoch != acct->recovery_epoch) {
        if (err_out) *err_out = 502;
        return 0;
    }
    if (current_chain_slot > sig->expiry_slot) {
        if (err_out) *err_out = 503;
        return 0;
    }
    mithril_slot_state_t *st = &acct->slots[sig->slot_id];
    if (sig->generation != st->generation) {
        if (err_out) *err_out = 504;
        return 0;
    }
    uint8_t zero25[25] = {0};
    if (memcmp(sig->next_commitment, zero25, 25) == 0 ||
        memcmp(sig->next_commitment, st->current_commitment, 25) == 0) {
        if (err_out) *err_out = 505;
        return 0;
    }

    u256_t rank = slot_derive_tx_rank(
        genesis, acct->account_id, acct->pub_seed,
        sig->recovery_epoch, sig->slot_id, sig->generation,
        st->current_commitment, sig->next_commitment,
        sig->expiry_slot, sig->salt, tx_msg, tx_len);
    uint8_t residuals[128];
    if (!rank_codec_decode(codec, rank, residuals)) {
        if (err_out) *err_out = 506;
        return 0;
    }

    uint8_t eff_seed[24];
    slot_derive_key_seed(acct->pub_seed, sig->recovery_epoch, sig->slot_id, sig->generation, eff_seed);
    uint32_t fpos = 0u;
    uint8_t recomputed_commit[25];
    slot_verify_rec(eff_seed, MITHRIL_A3B_DEPTH, 0, residuals, sig->frontier, &fpos, recomputed_commit);
    if (memcmp(recomputed_commit, st->current_commitment, 25) != 0) {
        if (err_out) *err_out = 507;
        return 0;
    }

    /* Atomic state rotation */
    memcpy(st->current_commitment, sig->next_commitment, 25);
    st->generation += 1ULL;
    if (err_out) *err_out = 0;
    return 1;
}

#endif /* MITHRIL_RENEWABLE_SLOTS_H */
