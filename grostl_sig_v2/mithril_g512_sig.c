#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#include "grostl_p512.h"
#include "rank_codec_c.h"

/* ============================================================================
 * Mithril Compact Post-Quantum Wallet Signature — Grøstl-P512 CPU Prototype
 *
 * Implements:
 *   - Profile A2  (144-bit rank, d=7, cap=15, U=53, K=84,  1,811 B auth)
 *   - Profile A3  (164-bit rank, d=7, cap=15, U=53, K=125, 1,811 B auth) [Primary]
 *   - Profile A3W (164-bit rank, d=8, cap=15, U=60, K=94,  1,986 B auth) [Optimized <2KB]
 * Over BOTH:
 *   - Construction B: Public-Mask DM-EM (1 private P512 perm / hash)
 *   - Construction C: 256-bit-Capacity Sponge-F (1 perm/chain, 2 perms/tree-node)
 *
 * Includes complete keygen, signing, independent native verification, canonical
 * serialization, public graph compilation, STARK witness & wiring export +
 * independent witness-graph verifier, multi-signer transaction test, and
 * 8 adversarial rejection tests.
 * ============================================================================ */

#define WALLET_HEIGHT 15u
#define MAX_FRONTIER  64u
#define MAX_PERMS     320u
#define MAX_WIRES     320u

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

typedef struct {
    const char *name;
    uint8_t profile_id;
    int depth, n_chains, cap, K, U, rank_bits;
    size_t auth_bytes;
} profile_spec_t;

static const profile_spec_t PROF_A2  = { "A2-144b-1811B",  2, 7, 128, 15,  84, 53, 144, 1811 };
static const profile_spec_t PROF_A3  = { "A3-164b-1811B",  3, 7, 128, 15, 125, 53, 164, 1811 };
static const profile_spec_t PROF_A3W = { "A3W-164b-1986B", 4, 8, 256, 15,  94, 60, 164, 1986 };

/* Canonical SHAKE256 rank derivation matching Mithril_Message_Encoding_Security.md */
static u256_t derive_tx_rank(
    const profile_spec_t *prof, mithril_hash_mode_t mode,
    const uint8_t genesis[32], const uint8_t account[32],
    const uint8_t pub_seed[24], const uint8_t root[25],
    uint32_t leaf_idx, const uint8_t salt[32],
    const uint8_t *tx_msg, size_t tx_len
) {
    size_t total_len = 20u + 1u + 1u + 32u + 32u + 24u + 25u + 4u + 32u + 4u + tx_len;
    uint8_t *buf = (uint8_t *)malloc(total_len);
    if (!buf) { fprintf(stderr, "FATAL: OOM in derive_tx_rank\n"); exit(1); }
    size_t pos = 0;
    memcpy(buf + pos, "MITHRIL-G512-RANK-V1", 20); pos += 20;
    buf[pos++] = prof->profile_id;
    buf[pos++] = (uint8_t)mode;
    memcpy(buf + pos, genesis, 32);  pos += 32;
    memcpy(buf + pos, account, 32);  pos += 32;
    memcpy(buf + pos, pub_seed, 24); pos += 24;
    memcpy(buf + pos, root, 25);     pos += 25;
    put_be32(buf + pos, leaf_idx);   pos += 4;
    memcpy(buf + pos, salt, 32);     pos += 32;
    put_be32(buf + pos, (uint32_t)tx_len); pos += 4;
    if (tx_len > 0) { memcpy(buf + pos, tx_msg, tx_len); pos += tx_len; }
    uint8_t xof[32];
    shake256_xof(buf, pos, xof, 32);
    free(buf);
    return u256_from_msb_bits(xof, prof->rank_bits);
}

/* Full OTS leaf computation: all n_chains endpoints + full binary endpoint tree */
static void compute_ots_leaf(
    const profile_spec_t *prof, mithril_hash_mode_t mode,
    const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t leaf_idx,
    uint8_t chain_vals[256][16][25], /* [chain][step 0..15] */
    uint8_t ep_tree[9][256][25],     /* [height 0..depth][idx] */
    uint8_t leaf_digest[25]
) {
    for (int c = 0; c < prof->n_chains; c++) {
        g512_derive_chain_start(sk, prof->profile_id, mode, pub_seed, leaf_idx, (uint32_t)c, chain_vals[c][0]);
        for (int s = 0; s < prof->cap; s++) {
            g512_hash_chain(mode, prof->profile_id, pub_seed, leaf_idx, (uint32_t)c, (uint16_t)s,
                            chain_vals[c][s], chain_vals[c][s + 1], NULL);
        }
        memcpy(ep_tree[0][c], chain_vals[c][prof->cap], 25);
    }
    for (int h = 1; h <= prof->depth; h++) {
        int cnt = prof->n_chains >> h;
        for (int i = 0; i < cnt; i++) {
            g512_hash_node(mode, MITHRIL_ROLE_ENDPOINT, prof->profile_id, pub_seed,
                           leaf_idx, (uint32_t)i, (uint16_t)h,
                           ep_tree[h - 1][2 * i], ep_tree[h - 1][2 * i + 1],
                           ep_tree[h][i], NULL, NULL);
        }
    }
    memcpy(leaf_digest, ep_tree[prof->depth][0], 25);
}

/* Wallet structure: generates `n_active_leaves` real distinct leaves (power of 2, e.g. 64 or 128)
 * inside a full height-15 wallet tree (upper 15 - log2(n_active) siblings deterministically derived
 * from sk so the wire format is the EXACT 15-level 1,811 B / 1,986 B structure with zero leaf reuse!). */
typedef struct {
    profile_spec_t prof;
    mithril_hash_mode_t mode;
    uint8_t sk[32];
    uint8_t pub_seed[24];
    uint8_t root[25];
    uint8_t account[32];
    uint32_t sub_height;      /* e.g. 6 (64 distinct leaves) */
    uint32_t n_sub_leaves;    /* 1 << sub_height */
    uint8_t *sub_tree;        /* [(sub_height+1)][n_sub_leaves][25] */
    uint8_t upper_sibs[15][25];
    uint32_t next_leaf;       /* monotone one-time leaf allocator */
} g512_wallet_t;

static void wallet_init(
    g512_wallet_t *w, const profile_spec_t *prof, mithril_hash_mode_t mode,
    const uint8_t sk[32], const uint8_t pub_seed[24], uint32_t sub_height
) {
    memset(w, 0, sizeof(*w));
    w->prof = *prof;
    w->mode = mode;
    memcpy(w->sk, sk, 32);
    memcpy(w->pub_seed, pub_seed, 24);
    w->sub_height = sub_height;
    w->n_sub_leaves = 1u << sub_height;
    w->sub_tree = (uint8_t *)calloc((size_t)(sub_height + 1u) * w->n_sub_leaves, 25u);

    uint8_t (*chain_vals)[16][25] = (uint8_t (*)[16][25])malloc(256u * 16u * 25u);
    uint8_t (*ep_tree)[256][25]   = (uint8_t (*)[256][25])malloc(9u * 256u * 25u);

    for (uint32_t q = 0; q < w->n_sub_leaves; q++) {
        uint8_t leaf_dig[25];
        compute_ots_leaf(prof, mode, sk, pub_seed, q, chain_vals, ep_tree, leaf_dig);
        memcpy(w->sub_tree + (size_t)q * 25u, leaf_dig, 25);
    }
    free(chain_vals);
    free(ep_tree);

    for (uint32_t h = 1; h <= sub_height; h++) {
        uint32_t cnt = w->n_sub_leaves >> h;
        const uint8_t *prev = w->sub_tree + (size_t)(h - 1u) * w->n_sub_leaves * 25u;
        uint8_t *cur        = w->sub_tree + (size_t)h * w->n_sub_leaves * 25u;
        for (uint32_t i = 0; i < cnt; i++) {
            g512_hash_node(mode, MITHRIL_ROLE_WALLET, prof->profile_id, pub_seed,
                           0u, i, (uint16_t)h,
                           prev + (size_t)(2u * i) * 25u, prev + (size_t)(2u * i + 1u) * 25u,
                           cur + (size_t)i * 25u, NULL, NULL);
        }
    }

    uint8_t cur_node[25];
    memcpy(cur_node, w->sub_tree + (size_t)sub_height * w->n_sub_leaves * 25u, 25);
    for (uint32_t h = sub_height + 1u; h <= WALLET_HEIGHT; h++) {
        /* Deterministic upper-tree right sibling (simulates remaining unused wallet subtrees) */
        uint8_t sib_in[40], sib_hash[32];
        memcpy(sib_in, "MITHRIL-UPPERSIB", 16);
        memcpy(sib_in + 16, pub_seed, 20);
        put_be32(sib_in + 36, h);
        SHA256(sib_in, 40, sib_hash);
        memcpy(w->upper_sibs[h - 1u], sib_hash, 25);
        uint8_t nxt[25];
        g512_hash_node(mode, MITHRIL_ROLE_WALLET, prof->profile_id, pub_seed,
                       0u, 0u, (uint16_t)h, cur_node, w->upper_sibs[h - 1u], nxt, NULL, NULL);
        memcpy(cur_node, nxt, 25);
    }
    memcpy(w->root, cur_node, 25);
    g512_derive_account(prof->profile_id, mode, pub_seed, w->root, w->account);
}

static void wallet_free(g512_wallet_t *w) { free(w->sub_tree); w->sub_tree = NULL; }

/* Canonical authorization packet (1,811 B for A2/A3, 1,986 B for A3W):
 *   [0]:          selector = (profile_id << 4) | hash_mode (1 B)
 *   [1..4]:       big-endian leaf_idx (4 B)
 *   [5..28]:      pub_seed (24 B)
 *   [29..53]:     wallet root (25 B)
 *   [54..85]:     salt (32 B)
 *   [86..]:       (U+1) frontier words (25 B each: 54*25=1350 B or 61*25=1525 B)
 *   [end-375..]:  15 wallet auth-path siblings (15*25 = 375 B) */
static void collect_frontier_rec(
    int d, int idx, const uint8_t *residuals,
    const uint8_t chain_vals[256][16][25], const uint8_t ep_tree[9][256][25],
    int cap, uint8_t frontier[][25], int *f_pos
) {
    /* Check if subtree (d, idx) has any active leaves */
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) {
        memcpy(frontier[(*f_pos)++], ep_tree[d][idx], 25);
        return;
    }
    if (d == 0) {
        int r = residuals[idx];
        memcpy(frontier[(*f_pos)++], chain_vals[idx][cap - r], 25);
        return;
    }
    collect_frontier_rec(d - 1, 2 * idx,     residuals, chain_vals, ep_tree, cap, frontier, f_pos);
    collect_frontier_rec(d - 1, 2 * idx + 1, residuals, chain_vals, ep_tree, cap, frontier, f_pos);
}

static size_t wallet_sign(
    g512_wallet_t *w, const rank_codec_t *codec,
    const uint8_t genesis[32], const uint8_t *tx_msg, size_t tx_len,
    const uint8_t salt[32], uint8_t *auth_out
) {
    if (w->next_leaf >= w->n_sub_leaves) { fprintf(stderr, "FATAL: wallet leaf budget exhausted\n"); exit(1); }
    uint32_t q = w->next_leaf++;

    u256_t rank = derive_tx_rank(&w->prof, w->mode, genesis, w->account, w->pub_seed, w->root, q, salt, tx_msg, tx_len);
    uint8_t residuals[256];
    if (!rank_codec_decode(codec, rank, residuals)) { fprintf(stderr, "FATAL: rank decode failed\n"); exit(1); }

    uint8_t (*chain_vals)[16][25] = (uint8_t (*)[16][25])malloc(256u * 16u * 25u);
    uint8_t (*ep_tree)[256][25]   = (uint8_t (*)[256][25])malloc(9u * 256u * 25u);
    uint8_t leaf_dig[25];
    compute_ots_leaf(&w->prof, w->mode, w->sk, w->pub_seed, q, chain_vals, ep_tree, leaf_dig);

    uint8_t frontier[MAX_FRONTIER][25];
    int f_pos = 0;
    collect_frontier_rec(w->prof.depth, 0, residuals, chain_vals, ep_tree, w->prof.cap, frontier, &f_pos);
    free(chain_vals);
    free(ep_tree);

    if (f_pos != w->prof.U + 1) { fprintf(stderr, "FATAL: frontier count %d != %d\n", f_pos, w->prof.U + 1); exit(1); }

    size_t pos = 0;
    auth_out[pos++] = (uint8_t)((w->prof.profile_id << 4) | (uint8_t)w->mode);
    put_be32(auth_out + pos, q); pos += 4;
    memcpy(auth_out + pos, w->pub_seed, 24); pos += 24;
    memcpy(auth_out + pos, w->root, 25);     pos += 25;
    memcpy(auth_out + pos, salt, 32);        pos += 32;
    for (int i = 0; i < f_pos; i++) { memcpy(auth_out + pos, frontier[i], 25); pos += 25; }

    /* 15 wallet siblings */
    for (uint32_t h = 0; h < WALLET_HEIGHT; h++) {
        if (h < w->sub_height) {
            uint32_t sib = (q >> h) ^ 1u;
            const uint8_t *lvl = w->sub_tree + (size_t)h * w->n_sub_leaves * 25u;
            memcpy(auth_out + pos, lvl + (size_t)sib * 25u, 25);
        } else {
            memcpy(auth_out + pos, w->upper_sibs[h], 25);
        }
        pos += 25;
    }
    return pos;
}

/* ============================================================================
 * Exported STARK Witness & Wiring Graph (for Mithril RS32 P512-MMO STARK!)
 * ============================================================================ */
typedef struct {
    int src_perm;       /* -1 if public frontier/sibling input, >=0 if previous perm output */
    int dst_perm;       /* -1 if final wallet root boundary, >=0 if next perm input */
    int dst_slot;       /* 0 = left/word (bytes 0..24), 1 = right (bytes 25..49 in Mode B, 0..24 of block2 in Mode C) */
    uint8_t pub_val[25];/* populated when src_perm == -1 or dst_perm == -1 */
} g512_wire_edge_t;

typedef struct {
    mithril_hash_mode_t mode;
    uint8_t profile_id;
    int n_perms;
    int n_wires;
    int n_chain_perms;
    int n_ep_perms;
    int n_wallet_perms;
    g512_perm_rec_t  perms[MAX_PERMS];
    g512_wire_edge_t wires[MAX_WIRES];
} g512_witness_graph_t;

static void verify_frontier_rec(
    const profile_spec_t *prof, mithril_hash_mode_t mode,
    const uint8_t pub_seed[24], uint32_t leaf_idx,
    int d, int idx, const uint8_t *residuals,
    const uint8_t *frontier_bytes, int *f_pos,
    uint8_t out_word[25], int *out_perm_id,
    g512_witness_graph_t *wg /* optional */
) {
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) {
        memcpy(out_word, frontier_bytes + (size_t)(*f_pos) * 25u, 25);
        (*f_pos)++;
        *out_perm_id = -1; /* public opaque subtree root */
        return;
    }
    if (d == 0) {
        int r = residuals[idx];
        uint8_t cur[25];
        memcpy(cur, frontier_bytes + (size_t)(*f_pos) * 25u, 25);
        (*f_pos)++;
        int prev_pid = -1;
        for (int s = prof->cap - r; s < prof->cap; s++) {
            uint8_t nxt[25];
            g512_perm_rec_t *rec = wg ? &wg->perms[wg->n_perms] : NULL;
            g512_hash_chain(mode, prof->profile_id, pub_seed, leaf_idx, (uint32_t)idx, (uint16_t)s, cur, nxt, rec);
            if (wg) {
                int pid = wg->n_perms++;
                wg->n_chain_perms++;
                g512_wire_edge_t *e = &wg->wires[wg->n_wires++];
                e->src_perm = prev_pid; e->dst_perm = pid; e->dst_slot = 0;
                if (prev_pid == -1) memcpy(e->pub_val, cur, 25);
                prev_pid = pid;
            }
            memcpy(cur, nxt, 25);
        }
        memcpy(out_word, cur, 25);
        *out_perm_id = prev_pid;
        return;
    }
    uint8_t lv[25], rv[25];
    int lpid = -1, rpid = -1;
    verify_frontier_rec(prof, mode, pub_seed, leaf_idx, d - 1, 2 * idx,     residuals, frontier_bytes, f_pos, lv, &lpid, wg);
    verify_frontier_rec(prof, mode, pub_seed, leaf_idx, d - 1, 2 * idx + 1, residuals, frontier_bytes, f_pos, rv, &rpid, wg);

    g512_perm_rec_t *r0 = wg ? &wg->perms[wg->n_perms] : NULL;
    g512_perm_rec_t *r1 = (wg && mode == HASH_MODE_SPONGE_F_256CAP) ? &wg->perms[wg->n_perms + 1] : NULL;
    int np = g512_hash_node(mode, MITHRIL_ROLE_ENDPOINT, prof->profile_id, pub_seed,
                            leaf_idx, (uint32_t)idx, (uint16_t)d, lv, rv, out_word, r0, r1);
    if (wg) {
        int pid0 = wg->n_perms;
        wg->n_perms += np;
        wg->n_ep_perms += np;
        g512_wire_edge_t *el = &wg->wires[wg->n_wires++];
        el->src_perm = lpid; el->dst_perm = pid0; el->dst_slot = 0;
        if (lpid == -1) memcpy(el->pub_val, lv, 25);

        g512_wire_edge_t *er = &wg->wires[wg->n_wires++];
        er->src_perm = rpid;
        er->dst_perm = (np == 2) ? (pid0 + 1) : pid0;
        er->dst_slot = (np == 2) ? 0 : 1;
        if (rpid == -1) memcpy(er->pub_val, rv, 25);

        *out_perm_id = pid0 + np - 1;
    }
}

/* Independent Native Verifier + optional STARK Witness/Wiring Exporter
 * Verifies ONLY from (expected_account, genesis, tx_msg, auth_bytes)! */
static int verify_authorization(
    const profile_spec_t *prof, mithril_hash_mode_t expected_mode,
    const rank_codec_t *codec, const uint8_t genesis[32],
    const uint8_t expected_account[32], const uint8_t *tx_msg, size_t tx_len,
    const uint8_t *auth, size_t auth_len,
    g512_witness_graph_t *wg_out /* optional */
) {
    if (auth_len != prof->auth_bytes) return -1;
    uint8_t sel = auth[0];
    if ((sel >> 4) != prof->profile_id || (sel & 0x0Fu) != (uint8_t)expected_mode) return -2;

    uint32_t leaf_idx = get_be32(auth + 1);
    if (leaf_idx >= (1u << WALLET_HEIGHT)) return -3;
    const uint8_t *pub_seed = auth + 5;
    const uint8_t *pub_root = auth + 29;
    const uint8_t *salt     = auth + 54;
    const uint8_t *frontier = auth + 86;
    const uint8_t *w_sibs   = frontier + (size_t)(prof->U + 1) * 25u;

    /* 1. Self-certifying account binding */
    uint8_t derived_acct[32];
    g512_derive_account(prof->profile_id, expected_mode, pub_seed, pub_root, derived_acct);
    if (memcmp(derived_acct, expected_account, 32) != 0) return -4;

    /* 2. Recompute SHAKE256 rank from full canonical transcript */
    u256_t rank = derive_tx_rank(prof, expected_mode, genesis, expected_account, pub_seed, pub_root, leaf_idx, salt, tx_msg, tx_len);
    uint8_t residuals[256];
    if (!rank_codec_decode(codec, rank, residuals)) return -5;

    if (wg_out) {
        memset(wg_out, 0, sizeof(*wg_out));
        wg_out->mode = expected_mode;
        wg_out->profile_id = prof->profile_id;
    }

    /* 3. Reconstruct chains + binary endpoint tree */
    int f_pos = 0, cur_pid = -1;
    uint8_t cur_node[25];
    verify_frontier_rec(prof, expected_mode, pub_seed, leaf_idx, prof->depth, 0, residuals,
                        frontier, &f_pos, cur_node, &cur_pid, wg_out);
    if (f_pos != prof->U + 1) return -6;

    /* 4. Reconstruct 15-level binary wallet tree */
    uint32_t node_pos = leaf_idx;
    for (uint32_t h = 1; h <= WALLET_HEIGHT; h++) {
        const uint8_t *sib = w_sibs + (size_t)(h - 1u) * 25u;
        int is_right = (int)(node_pos & 1u);
        uint32_t parent_idx = node_pos >> 1;
        uint8_t nxt[25];
        g512_perm_rec_t *r0 = wg_out ? &wg_out->perms[wg_out->n_perms] : NULL;
        g512_perm_rec_t *r1 = (wg_out && expected_mode == HASH_MODE_SPONGE_F_256CAP) ? &wg_out->perms[wg_out->n_perms + 1] : NULL;
        int np = g512_hash_node(expected_mode, MITHRIL_ROLE_WALLET, prof->profile_id, pub_seed,
                                0u, parent_idx, (uint16_t)h,
                                is_right ? sib : cur_node, is_right ? cur_node : sib,
                                nxt, r0, r1);
        if (wg_out) {
            int pid0 = wg_out->n_perms;
            wg_out->n_perms += np;
            wg_out->n_wallet_perms += np;
            /* Left child edge */
            g512_wire_edge_t *el = &wg_out->wires[wg_out->n_wires++];
            el->src_perm = is_right ? -1 : cur_pid;
            el->dst_perm = pid0;
            el->dst_slot = 0;
            if (is_right) memcpy(el->pub_val, sib, 25);
            /* Right child edge */
            g512_wire_edge_t *er = &wg_out->wires[wg_out->n_wires++];
            er->src_perm = is_right ? cur_pid : -1;
            er->dst_perm = (np == 2) ? (pid0 + 1) : pid0;
            er->dst_slot = (np == 2) ? 0 : 1;
            if (!is_right) memcpy(er->pub_val, sib, 25);
            cur_pid = pid0 + np - 1;
        }
        memcpy(cur_node, nxt, 25);
        node_pos = parent_idx;
    }

    if (wg_out) {
        g512_wire_edge_t *ef = &wg_out->wires[wg_out->n_wires++];
        ef->src_perm = cur_pid; ef->dst_perm = -1; ef->dst_slot = 0;
        memcpy(ef->pub_val, pub_root, 25);
    }

    return (memcmp(cur_node, pub_root, 25) == 0) ? 0 : -7;
}

/* Independent Public-Graph Topology Compiler (no private witness values needed):
 * Derives the exact expected perm count, wiring edges, public boundaries, and root constraint
 * purely from (prof, expected_mode, codec, genesis, expected_account, tx_msg, auth_bytes). */
static void compile_expected_frontier_rec(
    const profile_spec_t *prof, mithril_hash_mode_t mode,
    int d, int idx, const uint8_t *residuals,
    const uint8_t *frontier_bytes, int *f_pos,
    int *out_perm_id, g512_witness_graph_t *exp_wg
) {
    int span = 1 << d, start = idx * span;
    int any = 0;
    for (int i = 0; i < span; i++) if (residuals[start + i] > 0) { any = 1; break; }
    if (!any) {
        (*f_pos)++;
        *out_perm_id = -1;
        return;
    }
    if (d == 0) {
        int r = residuals[idx];
        const uint8_t *fw = frontier_bytes + (size_t)(*f_pos) * 25u;
        (*f_pos)++;
        int prev_pid = -1;
        for (int s = prof->cap - r; s < prof->cap; s++) {
            int pid = exp_wg->n_perms++;
            exp_wg->n_chain_perms++;
            g512_wire_edge_t *e = &exp_wg->wires[exp_wg->n_wires++];
            e->src_perm = prev_pid; e->dst_perm = pid; e->dst_slot = 0;
            if (prev_pid == -1) memcpy(e->pub_val, fw, 25);
            prev_pid = pid;
        }
        *out_perm_id = prev_pid;
        return;
    }
    int f_pos_l_start = *f_pos;
    int lpid = -1, rpid = -1;
    compile_expected_frontier_rec(prof, mode, d - 1, 2 * idx,     residuals, frontier_bytes, f_pos, &lpid, exp_wg);
    int f_pos_r_start = *f_pos;
    compile_expected_frontier_rec(prof, mode, d - 1, 2 * idx + 1, residuals, frontier_bytes, f_pos, &rpid, exp_wg);

    int np = (mode == HASH_MODE_SPONGE_F_256CAP) ? 2 : 1;
    int pid0 = exp_wg->n_perms;
    exp_wg->n_perms += np;
    exp_wg->n_ep_perms += np;

    g512_wire_edge_t *el = &exp_wg->wires[exp_wg->n_wires++];
    el->src_perm = lpid; el->dst_perm = pid0; el->dst_slot = 0;
    if (lpid == -1) memcpy(el->pub_val, frontier_bytes + (size_t)f_pos_l_start * 25u, 25);

    g512_wire_edge_t *er = &exp_wg->wires[exp_wg->n_wires++];
    er->src_perm = rpid;
    er->dst_perm = (np == 2) ? (pid0 + 1) : pid0;
    er->dst_slot = (np == 2) ? 0 : 1;
    if (rpid == -1) memcpy(er->pub_val, frontier_bytes + (size_t)f_pos_r_start * 25u, 25);

    *out_perm_id = pid0 + np - 1;
}

/* Independent STARK Authorization Graph Verifier:
 * 1. Independently derives the expected public graph (perm count, every wire edge,
 *    every public frontier/sibling input, and the final wallet root boundary) from
 *    public authorization bytes + tx_msg + expected_account.
 * 2. Rejects any deleted/altered wiring edge or missing root constraint.
 * 3. Verifies EVERY P512-MMO row AND EVERY wiring constraint on the witness. */
static int verify_exported_witness_graph(
    const profile_spec_t *prof, mithril_hash_mode_t expected_mode,
    const rank_codec_t *codec, const uint8_t genesis[32],
    const uint8_t expected_account[32], const uint8_t *tx_msg, size_t tx_len,
    const uint8_t *auth, size_t auth_len,
    const g512_witness_graph_t *wg
) {
    if (auth_len != prof->auth_bytes) return -1;
    uint8_t sel = auth[0];
    if ((sel >> 4) != prof->profile_id || (sel & 0x0Fu) != (uint8_t)expected_mode) return -2;
    if (wg->profile_id != prof->profile_id || wg->mode != expected_mode) return -3;

    uint32_t leaf_idx = get_be32(auth + 1);
    if (leaf_idx >= (1u << WALLET_HEIGHT)) return -4;
    const uint8_t *pub_seed = auth + 5;
    const uint8_t *pub_root = auth + 29;
    const uint8_t *salt     = auth + 54;
    const uint8_t *frontier = auth + 86;
    const uint8_t *w_sibs   = frontier + (size_t)(prof->U + 1) * 25u;

    uint8_t derived_acct[32];
    g512_derive_account(prof->profile_id, expected_mode, pub_seed, pub_root, derived_acct);
    if (memcmp(derived_acct, expected_account, 32) != 0) return -5;

    u256_t rank = derive_tx_rank(prof, expected_mode, genesis, expected_account, pub_seed, pub_root, leaf_idx, salt, tx_msg, tx_len);
    uint8_t residuals[256];
    if (!rank_codec_decode(codec, rank, residuals)) return -6;

    /* Independently compile expected public topology */
    g512_witness_graph_t exp_wg;
    memset(&exp_wg, 0, sizeof(exp_wg));
    int f_pos = 0, cur_pid = -1;
    compile_expected_frontier_rec(prof, expected_mode, prof->depth, 0, residuals, frontier, &f_pos, &cur_pid, &exp_wg);
    if (f_pos != prof->U + 1) return -7;

    uint32_t node_pos = leaf_idx;
    int np_w = (expected_mode == HASH_MODE_SPONGE_F_256CAP) ? 2 : 1;
    for (uint32_t h = 1; h <= WALLET_HEIGHT; h++) {
        const uint8_t *sib = w_sibs + (size_t)(h - 1u) * 25u;
        int is_right = (int)(node_pos & 1u);
        int pid0 = exp_wg.n_perms;
        exp_wg.n_perms += np_w;
        exp_wg.n_wallet_perms += np_w;
        g512_wire_edge_t *el = &exp_wg.wires[exp_wg.n_wires++];
        el->src_perm = is_right ? -1 : cur_pid;
        el->dst_perm = pid0;
        el->dst_slot = 0;
        if (is_right) memcpy(el->pub_val, sib, 25);
        g512_wire_edge_t *er = &exp_wg.wires[exp_wg.n_wires++];
        er->src_perm = is_right ? cur_pid : -1;
        er->dst_perm = (np_w == 2) ? (pid0 + 1) : pid0;
        er->dst_slot = (np_w == 2) ? 0 : 1;
        if (!is_right) memcpy(er->pub_val, sib, 25);
        cur_pid = pid0 + np_w - 1;
        node_pos >>= 1;
    }
    g512_wire_edge_t *ef = &exp_wg.wires[exp_wg.n_wires++];
    ef->src_perm = cur_pid; ef->dst_perm = -1; ef->dst_slot = 0;
    memcpy(ef->pub_val, pub_root, 25);

    /* Reject if exported graph is missing any permutation, wiring edge, or final root constraint */
    if (wg->n_perms != exp_wg.n_perms) return -10;
    if (wg->n_wires != exp_wg.n_wires) return -11;
    for (int w = 0; w < exp_wg.n_wires; w++) {
        const g512_wire_edge_t *ea = &wg->wires[w];
        const g512_wire_edge_t *eb = &exp_wg.wires[w];
        if (ea->src_perm != eb->src_perm || ea->dst_perm != eb->dst_perm || ea->dst_slot != eb->dst_slot)
            return -12;
        if ((eb->src_perm == -1 || eb->dst_perm == -1) && memcmp(ea->pub_val, eb->pub_val, 25) != 0)
            return -13;
    }

    /* 1. Verify every P512-MMO row (exact STARK Stage 1-3 relation!) */
    for (int i = 0; i < wg->n_perms; i++) {
        uint8_t chk[64];
        grostl_p512_mmo(wg->perms[i].in64, chk);
        if (memcmp(chk, wg->perms[i].out_mmo64, 64) != 0) return -100 - i;
    }
    /* 2. Verify every wiring edge + public boundary */
    for (int w = 0; w < wg->n_wires; w++) {
        const g512_wire_edge_t *e = &wg->wires[w];
        uint8_t src_val[25];
        if (e->src_perm == -1) {
            memcpy(src_val, e->pub_val, 25);
        } else {
            const g512_perm_rec_t *sp = &wg->perms[e->src_perm];
            if (wg->mode == HASH_MODE_DM_EM_1PERM) {
                for (int b = 0; b < 25; b++) src_val[b] = sp->out_mmo64[b] ^ sp->pub_ctx64[b];
            } else {
                for (int b = 0; b < 25; b++) src_val[b] = sp->out_mmo64[b] ^ sp->in64[b];
            }
        }
        if (e->dst_perm == -1) {
            if (memcmp(src_val, e->pub_val, 25) != 0) return -200 - w;
        } else {
            const g512_perm_rec_t *dp = &wg->perms[e->dst_perm];
            int off = (e->dst_slot == 1) ? 25 : 0;
            uint8_t dst_val[25];
            for (int b = 0; b < 25; b++) dst_val[b] = dp->in64[off + b] ^ dp->pub_ctx64[off + b];
            if (memcmp(src_val, dst_val, 25) != 0) return -300 - w;
        }
    }
    /* 3. For Mode C 2-block tree nodes, verify 512-bit state chaining S1 between sub_block 0 and 1! */
    if (wg->mode == HASH_MODE_SPONGE_F_256CAP) {
        for (int i = 0; i + 1 < wg->n_perms; i++) {
            if (wg->perms[i].role != MITHRIL_ROLE_CHAIN && wg->perms[i].sub_block == 0) {
                uint8_t s1[64];
                for (int b = 0; b < 32; b++) s1[b] = wg->perms[i].out_mmo64[b] ^ wg->perms[i].in64[b];
                for (int b = 32; b < 64; b++) s1[b] = wg->perms[i].out_mmo64[b];
                if (memcmp(s1, wg->perms[i + 1].pub_ctx64, 64) != 0) return -400 - i;
            }
        }
    }
    return 0;
}

static void run_profile_suite(const profile_spec_t *prof, mithril_hash_mode_t mode) {
    rank_codec_t codec;
    rank_codec_init(&codec, prof->depth, prof->cap, prof->K, prof->U, prof->rank_bits);

    uint8_t genesis[32], skA[32], seedA[24], skB[32], seedB[24], tx_msg[150];
    for (int i = 0; i < 32; i++) { genesis[i] = (uint8_t)(0x11 + i); skA[i] = (uint8_t)(0xA0 + i); skB[i] = (uint8_t)(0xB0 + i); }
    for (int i = 0; i < 24; i++) { seedA[i] = (uint8_t)(0x21 + i); seedB[i] = (uint8_t)(0x51 + i); }
    for (int i = 0; i < 150; i++) tx_msg[i] = (uint8_t)((i * 37 + 13) & 0xFF);

    double t_kg0 = now_ms();
    g512_wallet_t wA, wB;
    wallet_init(&wA, prof, mode, skA, seedA, 6u); /* 64 real distinct leaves (subtree of H=15 wallet; upper siblings synthetic) */
    double t_kg_ms = now_ms() - t_kg0;
    wallet_init(&wB, prof, mode, skB, seedB, 4u); /* 16 distinct leaves for multi-signer & cross-wallet attack */

    /* Benchmark 62 distinct-leaf signings (reserve leaf 62 for multi-signer, leaf 63 for >849B large-tx test) */
    uint8_t auths[62][2048];
    size_t auth_lens[62];
    double t_sign0 = now_ms();
    for (int i = 0; i < 62; i++) {
        uint8_t salt[32];
        for (int b = 0; b < 32; b++) salt[b] = (uint8_t)((i * 53 + b * 17 + 7) & 0xFF);
        tx_msg[0] = (uint8_t)i;
        auth_lens[i] = wallet_sign(&wA, &codec, genesis, tx_msg, sizeof(tx_msg), salt, auths[i]);
    }
    double t_sign_ms = (now_ms() - t_sign0) / 62.0;

    double t_ver0 = now_ms();
    int all_ok = 1;
    for (int i = 0; i < 62; i++) {
        tx_msg[0] = (uint8_t)i;
        if (verify_authorization(prof, mode, &codec, genesis, wA.account, tx_msg, sizeof(tx_msg), auths[i], auth_lens[i], NULL) != 0)
            all_ok = 0;
    }
    double t_ver_ms = (now_ms() - t_ver0) / 62.0;

    /* Export STARK witness + wiring graph for leaf 0 and verify independently */
    g512_witness_graph_t wg;
    tx_msg[0] = 0;
    int v_wg = verify_authorization(prof, mode, &codec, genesis, wA.account, tx_msg, sizeof(tx_msg), auths[0], auth_lens[0], &wg);
    int g_chk = verify_exported_witness_graph(prof, mode, &codec, genesis, wA.account, tx_msg, sizeof(tx_msg), auths[0], auth_lens[0], &wg);

    /* True 2-signer multi-signer tx test (BOTH Wallet A leaf 62 AND Wallet B leaf 0 sign and verify on shared multi_tx) */
    uint8_t multi_tx[150]; memcpy(multi_tx, tx_msg, 150); multi_tx[1] = 0xEE;
    uint8_t saltA_m[32] = {1,2,3,4,5,6,7,8,9};
    uint8_t saltB_m[32] = {9,8,7,6,5,4,3,2,1};
    uint8_t authA_m[2048], authB_m[2048];
    size_t lenA_m = wallet_sign(&wA, &codec, genesis, multi_tx, sizeof(multi_tx), saltA_m, authA_m);
    size_t lenB_m = wallet_sign(&wB, &codec, genesis, multi_tx, sizeof(multi_tx), saltB_m, authB_m);
    int multi_ok = (verify_authorization(prof, mode, &codec, genesis, wA.account, multi_tx, sizeof(multi_tx), authA_m, lenA_m, NULL) == 0)
                && (verify_authorization(prof, mode, &codec, genesis, wB.account, multi_tx, sizeof(multi_tx), authB_m, lenB_m, NULL) == 0);

    /* Oversized message test (2,048 B > old 849 B limit) using Wallet A leaf 63 */
    uint8_t big_tx[2048];
    for (int i = 0; i < 2048; i++) big_tx[i] = (uint8_t)((i * 29 + 5) & 0xFF);
    uint8_t salt_big[32] = {0x42, 0x24};
    uint8_t auth_big[2048];
    size_t len_big = wallet_sign(&wA, &codec, genesis, big_tx, sizeof(big_tx), salt_big, auth_big);
    int big_ok = (verify_authorization(prof, mode, &codec, genesis, wA.account, big_tx, sizeof(big_tx), auth_big, len_big, NULL) == 0);

    /* 10 Adversarial Rejection Tests */
    int adv_rej = 0;
    uint8_t bad_tx[150]; memcpy(bad_tx, tx_msg, 150); bad_tx[10] ^= 0x01;
    /* 1. Modified tx message */
    if (verify_authorization(prof, mode, &codec, genesis, wA.account, bad_tx, 150, auths[0], auth_lens[0], NULL) != 0) adv_rej++;
    /* 2. Signer substitution (verify A's auth against B's account) */
    if (verify_authorization(prof, mode, &codec, genesis, wB.account, tx_msg, 150, auths[0], auth_lens[0], NULL) != 0) adv_rej++;
    /* 3. Malformed chain value (flip 1 bit in frontier[0]) */
    uint8_t bad_auth[2048]; memcpy(bad_auth, auths[0], auth_lens[0]); bad_auth[86] ^= 0x01;
    if (verify_authorization(prof, mode, &codec, genesis, wA.account, tx_msg, 150, bad_auth, auth_lens[0], NULL) != 0) adv_rej++;
    /* 4. Incorrect tree position (flip 1 bit in leaf_idx) */
    memcpy(bad_auth, auths[0], auth_lens[0]); bad_auth[4] ^= 0x01;
    if (verify_authorization(prof, mode, &codec, genesis, wA.account, tx_msg, 150, bad_auth, auth_lens[0], NULL) != 0) adv_rej++;
    /* 5. Cross-wallet node substitution (copy valid frontier word from Wallet B into Wallet A) */
    memcpy(bad_auth, auths[0], auth_lens[0]); memcpy(bad_auth + 86, authB_m + 86, 25);
    if (verify_authorization(prof, mode, &codec, genesis, wA.account, tx_msg, 150, bad_auth, auth_lens[0], NULL) != 0) adv_rej++;
    /* 6. Swapped sibling in wallet path */
    memcpy(bad_auth, auths[0], auth_lens[0]); memcpy(bad_auth + auth_lens[0] - 25, bad_auth + auth_lens[0] - 50, 25);
    if (verify_authorization(prof, mode, &codec, genesis, wA.account, tx_msg, 150, bad_auth, auth_lens[0], NULL) != 0) adv_rej++;
    /* 7. Bit-flipped permutation input in exported STARK witness graph */
    g512_witness_graph_t bad_wg = wg; bad_wg.perms[0].in64[0] ^= 0x01;
    if (verify_exported_witness_graph(prof, mode, &codec, genesis, wA.account, tx_msg, 150, auths[0], auth_lens[0], &bad_wg) != 0) adv_rej++;
    /* 8. Cross-mode domain confusion (verify Mode B auth under Mode C or vice versa) */
    mithril_hash_mode_t other_mode = (mode == HASH_MODE_DM_EM_1PERM) ? HASH_MODE_SPONGE_F_256CAP : HASH_MODE_DM_EM_1PERM;
    if (verify_authorization(prof, other_mode, &codec, genesis, wA.account, tx_msg, 150, auths[0], auth_lens[0], NULL) != 0) adv_rej++;
    /* 9. Delete EVERY wiring edge from exported witness graph (audit regression test) */
    bad_wg = wg; bad_wg.n_wires = 0;
    if (verify_exported_witness_graph(prof, mode, &codec, genesis, wA.account, tx_msg, 150, auths[0], auth_lens[0], &bad_wg) != 0) adv_rej++;
    /* 10. Delete final root constraint from exported witness graph (audit regression test) */
    bad_wg = wg; bad_wg.n_wires = wg.n_wires - 1;
    if (verify_exported_witness_graph(prof, mode, &codec, genesis, wA.account, tx_msg, 150, auths[0], auth_lens[0], &bad_wg) != 0) adv_rej++;

    int sigs_per_262k = 262144 / wg.n_perms;
    int pub_perms = (mode == HASH_MODE_DM_EM_1PERM) ? (wg.n_perms * 2) : (prof->K + prof->U + 15);
    double kg_per_leaf_ms = t_kg_ms / 64.0;
    /* Modeled H100 throughput anchored to measured Phase 3D 79.6 ms (wl=3) and 25 ms target */
    double h100_now_sps  = (double)sigs_per_262k / 0.0796;
    double h100_25ms_sps = (double)sigs_per_262k / 0.0250;

    printf("[%s | %s]\n", prof->name, mode == HASH_MODE_DM_EM_1PERM ? "ModeB:DM-EM-1perm" : "ModeC:SpongeF-256cap");
    printf("  Wire=%zu B | Perms/sig=%d (chain=%d, ep=%d, wallet=%d) | Wires=%d | PubGrøstl=%d + 3 Keccak\n",
           auth_lens[0], wg.n_perms, wg.n_chain_perms, wg.n_ep_perms, wg.n_wallet_perms, wg.n_wires, pub_perms);
    printf("  Correctness: 62-distinct-leaf=%s | 2-signer=%s | 2KB-tx=%s | auth-graph=%s | adversarial=%d/10 REJECTED\n",
           all_ok ? "PASS" : "FAIL", multi_ok ? "PASS" : "FAIL", big_ok ? "PASS" : "FAIL",
           (v_wg == 0 && g_chk == 0) ? "PASS" : "FAIL", adv_rej);
    printf("  CPU Latency (1 core, 64-leaf subtree): keygen=%.2f ms/leaf | sign=%.3f ms | native_verify=%.3f ms\n",
           kg_per_leaf_ms, t_sign_ms, t_ver_ms);
    printf("  262K Batch: %d sigs/batch (0 padding waste) | H100 modeled: %.1fK sigs/s (@79.6ms) -> %.1fK sigs/s (@25ms)\n\n",
           sigs_per_262k, h100_now_sps / 1e3, h100_25ms_sps / 1e3);

    wallet_free(&wA);
    wallet_free(&wB);
}

int main(void) {
    printf("===================================================================================\n");
    printf("Mithril Compact Post-Quantum Wallet Signature — Grøstl-P512 Prototype & Review\n");
    printf("===================================================================================\n\n");

    /* Cross-check C rank codec against reference A2 and A3 ranks */
    {
        rank_codec_t cA2, cA3;
        rank_codec_init(&cA2, 7, 15,  84, 53, 144);
        rank_codec_init(&cA3, 7, 15, 125, 53, 164);
        /* A2 ref rank: 0x0d7103971c5bfac3b787e1488a49eec93c0a (144 bits) */
        uint8_t a2_b[18] = {0x0d,0x71,0x03,0x97,0x1c,0x5b,0xfa,0xc3,0xb7,0x87,0xe1,0x48,0x8a,0x49,0xee,0xc9,0x3c,0x0a};
        /* A3 ref rank: 0xd64665dfbf17c12451df03c3353ff59eec47b65a5 (164 bits -> top 164 bits of 21 bytes) */
        uint8_t a3_b[21] = {0xd6,0x46,0x65,0xdf,0xbf,0x17,0xc1,0x24,0x51,0xdf,0x03,0xc3,0x35,0x3f,0xf5,0x9e,0xec,0x47,0xb6,0x5a,0x50};
        uint8_t rA2[128], rA3[128];
        int ok2 = rank_codec_decode(&cA2, u256_from_msb_bits(a2_b, 144), rA2);
        int ok3 = rank_codec_decode(&cA3, u256_from_msb_bits(a3_b, 164), rA3);
        int sum2 = 0, act2 = 0, sum3 = 0, act3 = 0;
        for (int i = 0; i < 128; i++) { sum2 += rA2[i]; if (rA2[i]) act2++; sum3 += rA3[i]; if (rA3[i]) act3++; }
        printf("[CODEC CROSS-CHECK] A2: ok=%d sum=%d (exp 84) active=%d (exp 25) | A3: ok=%d sum=%d (exp 125) active=%d (exp 35)\n\n",
               ok2, sum2, act2, ok3, sum3, act3);
    }

    run_profile_suite(&PROF_A2,  HASH_MODE_DM_EM_1PERM);
    run_profile_suite(&PROF_A3,  HASH_MODE_DM_EM_1PERM);
    run_profile_suite(&PROF_A3W, HASH_MODE_DM_EM_1PERM);
    run_profile_suite(&PROF_A2,  HASH_MODE_SPONGE_F_256CAP);
    run_profile_suite(&PROF_A3,  HASH_MODE_SPONGE_F_256CAP);
    run_profile_suite(&PROF_A3W, HASH_MODE_SPONGE_F_256CAP);
    return 0;
}
