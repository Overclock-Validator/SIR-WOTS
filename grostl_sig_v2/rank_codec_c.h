#ifndef MITHRIL_RANK_CODEC_C_H
#define MITHRIL_RANK_CODEC_C_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>

/* ============================================================================
 * Native C 256-bit Exact Combinatorial Rank/Unrank Codec
 * Matches msg_encoding_ref/alternatives/reference/rank_codec.py bit-for-bit!
 * Supports A2 (d=7, cap=15, K=84, U=53, 144b), A3 (d=7, cap=15, K=125, U=53, 164b),
 * and A3W (d=8, cap=15, K=94, U=60, 164b, 1986 B).
 * ============================================================================ */

typedef struct { uint64_t w[4]; } u256_t; /* little-endian limbs */

static inline u256_t u256_zero(void) { u256_t r = {{0,0,0,0}}; return r; }
static inline u256_t u256_from_u64(uint64_t v) { u256_t r = {{v,0,0,0}}; return r; }
static inline int u256_is_zero(u256_t a) { return (a.w[0] | a.w[1] | a.w[2] | a.w[3]) == 0ULL; }

static inline int u256_cmp(u256_t a, u256_t b) {
    for (int i = 3; i >= 0; i--) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

static inline u256_t u256_add(u256_t a, u256_t b) {
    u256_t r;
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; i++) {
        c += (unsigned __int128)a.w[i] + (unsigned __int128)b.w[i];
        r.w[i] = (uint64_t)c;
        c >>= 64;
    }
    return r;
}

static inline u256_t u256_sub(u256_t a, u256_t b) {
    u256_t r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; i++) {
        unsigned __int128 ai = a.w[i], bi = (unsigned __int128)b.w[i] + borrow;
        if (ai >= bi) { r.w[i] = (uint64_t)(ai - bi); borrow = 0; }
        else          { r.w[i] = (uint64_t)((((unsigned __int128)1 << 64) + ai) - bi); borrow = 1; }
    }
    return r;
}

static inline u256_t u256_mul(u256_t a, u256_t b) {
    u256_t r = u256_zero();
    for (int i = 0; i < 4; i++) {
        if (!a.w[i]) continue;
        unsigned __int128 carry = 0;
        for (int j = 0; i + j < 4; j++) {
            unsigned __int128 cur = (unsigned __int128)r.w[i + j] +
                                    (unsigned __int128)a.w[i] * (unsigned __int128)b.w[j] + carry;
            r.w[i + j] = (uint64_t)cur;
            carry = cur >> 64;
        }
    }
    return r;
}

static inline void u256_divmod(u256_t a, u256_t b, u256_t *q_out, u256_t *r_out) {
    u256_t q = u256_zero(), rem = u256_zero();
    int top = 255;
    while (top >= 0 && !((a.w[top >> 6] >> (top & 63)) & 1ULL)) top--;
    for (int i = top; i >= 0; i--) {
        /* rem <<= 1 */
        rem.w[3] = (rem.w[3] << 1) | (rem.w[2] >> 63);
        rem.w[2] = (rem.w[2] << 1) | (rem.w[1] >> 63);
        rem.w[1] = (rem.w[1] << 1) | (rem.w[0] >> 63);
        rem.w[0] = (rem.w[0] << 1) | ((a.w[i >> 6] >> (i & 63)) & 1ULL);
        if (u256_cmp(rem, b) >= 0) {
            rem = u256_sub(rem, b);
            q.w[i >> 6] |= 1ULL << (i & 63);
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = rem;
}

/* Extract top `rank_bits` (MSB-first) from SHAKE256 output bytes into u256_t */
static inline u256_t u256_from_msb_bits(const uint8_t *bytes, int rank_bits) {
    u256_t r = u256_zero();
    for (int i = 0; i < rank_bits; i++) {
        uint64_t bit = (bytes[i >> 3] >> (7 - (i & 7))) & 1u;
        int dst = rank_bits - 1 - i;
        r.w[dst >> 6] |= bit << (dst & 63);
    }
    return r;
}

#define CODEC_MAX_D 8
#define CODEC_MAX_U 64
#define CODEC_MAX_A 64
#define CODEC_MAX_K 140

typedef struct {
    int depth;      /* 7 (128 chains) or 8 (256 chains) */
    int n_chains;   /* 1 << depth */
    int cap;        /* 15 */
    int total;      /* K: 84 (A2), 125 (A3), 94 (A3W) */
    int max_nodes;  /* U: 53 (A2/A3), 60 (A3W) */
    int rank_bits;  /* 144 (A2) or 164 (A3/A3W) */
    int fast128_ok; /* 1 if all shapes and comp fit in unsigned __int128 */
    int child64_ok; /* 1 if all shapes[d <= depth-1] fit in uint64_t (59b for A3!) */
    /* shapes[d][u][a] = exact count of ordered trees of depth d with u internal nodes and a active leaves */
    u256_t shapes[CODEC_MAX_D + 1][CODEC_MAX_U + 1][CODEC_MAX_A + 1];
    /* comp[a][k] = exact count of positive compositions of k into a parts in 1..cap */
    u256_t comp[CODEC_MAX_A + 1][CODEC_MAX_K + 1];
    /* Fast __uint128_t / uint64_t mirrors & exact non-zero bounds */
    unsigned __int128 shapes128[CODEC_MAX_D + 1][CODEC_MAX_U + 1][CODEC_MAX_A + 1];
    uint64_t          shapes64[CODEC_MAX_D + 1][CODEC_MAX_U + 1][CODEC_MAX_A + 1];
    unsigned __int128 comp128[CODEC_MAX_A + 1][CODEC_MAX_K + 1];
    unsigned __int128 root_lu_end[CODEC_MAX_A + 1][CODEC_MAX_U + 1]; /* prefix sum over lu at (depth, max_nodes, a) */
    int8_t min_a[CODEC_MAX_D + 1][CODEC_MAX_U + 1];
    int8_t max_a[CODEC_MAX_D + 1][CODEC_MAX_U + 1];
    /* blocks for fixed_nodes=true (u == max_nodes) */
    int    n_blocks;
    u256_t blk_start[CODEC_MAX_A + 1];
    u256_t blk_size[CODEC_MAX_A + 1];
    u256_t blk_end[CODEC_MAX_A + 1];
    int    blk_a[CODEC_MAX_A + 1];
    u256_t cardinality;
} rank_codec_t;

static inline int u256_fits_u128(u256_t a) { return (a.w[2] | a.w[3]) == 0ULL; }
static inline unsigned __int128 u256_to_u128(u256_t a) {
    return ((unsigned __int128)a.w[1] << 64) | (unsigned __int128)a.w[0];
}

/* Fast exact division of u256_t a (with quotient < 2^128) by non-zero u128 b */
static inline void u256_divmod_u128(
    u256_t a, unsigned __int128 b, unsigned __int128 *q_out, unsigned __int128 *r_out
) {
    if (u256_fits_u128(a)) {
        unsigned __int128 av = u256_to_u128(a);
        *q_out = av / b;
        *r_out = av % b;
        return;
    }
    int top_a = -1;
    for (int i = 3; i >= 0; i--) {
        if (a.w[i]) { top_a = i * 64 + (63 - __builtin_clzll(a.w[i])); break; }
    }
    uint64_t bhi = (uint64_t)(b >> 64), blo = (uint64_t)b;
    int top_b = bhi ? (64 + (63 - __builtin_clzll(bhi))) : (63 - __builtin_clzll(blo));
    if (top_a < top_b) { *q_out = 0; *r_out = u256_to_u128(a); return; }

    unsigned __int128 rem = 0, q = 0;
    int shift0 = top_a - top_b;
    int start_bit = shift0 + 1;
    for (int i = top_a; i >= start_bit; i--)
        rem = (rem << 1) | ((a.w[i >> 6] >> (i & 63)) & 1ULL);

    for (int i = shift0; i >= 0; i--) {
        unsigned __int128 bit = (a.w[i >> 6] >> (i & 63)) & 1ULL;
        unsigned __int128 carry = rem >> 127;
        rem = (rem << 1) | bit;
        if (carry || rem >= b) {
            rem -= b;
            q |= ((unsigned __int128)1 << i);
        }
    }
    *q_out = q;
    *r_out = rem;
}

static void rank_codec_init(rank_codec_t *c, int depth, int cap, int total, int max_nodes, int rank_bits) {
    memset(c, 0, sizeof(*c));
    c->depth = depth;
    c->n_chains = 1 << depth;
    c->cap = cap;
    c->total = total;
    c->max_nodes = max_nodes;
    c->rank_bits = rank_bits;
    c->fast128_ok = 1;
    c->child64_ok = 1;

    /* Base depth 0 */
    c->shapes[0][0][0] = u256_from_u64(1);
    c->shapes[0][0][1] = u256_from_u64(1);
    for (int d = 1; d <= depth; d++) {
        c->shapes[d][0][0] = u256_from_u64(1);
        int prev_max_a = (1 << (d - 1));
        if (prev_max_a > CODEC_MAX_A) prev_max_a = CODEC_MAX_A;
        for (int u = 0; u < max_nodes; u++) {
            for (int a = 0; a <= prev_max_a; a++) {
                u256_t lv = c->shapes[d - 1][u][a];
                if (u256_is_zero(lv)) continue;
                for (int v = 0; 1 + u + v <= max_nodes; v++) {
                    for (int b = 0; b <= prev_max_a && a + b <= CODEC_MAX_A; b++) {
                        if (a + b == 0) continue;
                        u256_t rv = c->shapes[d - 1][v][b];
                        if (u256_is_zero(rv)) continue;
                        c->shapes[d][1 + u + v][a + b] = u256_add(c->shapes[d][1 + u + v][a + b], u256_mul(lv, rv));
                    }
                }
            }
        }
    }

    /* Populate fast128/shapes64 tables and exact non-zero (min_a, max_a) bounds */
    for (int d = 0; d <= depth; d++) {
        for (int u = 0; u <= max_nodes; u++) {
            int mn = CODEC_MAX_A + 1, mx = -1;
            for (int a = 0; a <= CODEC_MAX_A; a++) {
                u256_t v = c->shapes[d][u][a];
                if (!u256_is_zero(v)) {
                    if (a < mn) mn = a;
                    if (a > mx) mx = a;
                    if (u256_fits_u128(v)) {
                        unsigned __int128 v128 = u256_to_u128(v);
                        c->shapes128[d][u][a] = v128;
                        if (v128 <= (unsigned __int128)UINT64_MAX) c->shapes64[d][u][a] = (uint64_t)v128;
                        else if (d < depth) c->child64_ok = 0;
                    } else {
                        c->fast128_ok = 0;
                        if (d < depth) c->child64_ok = 0;
                    }
                }
            }
            c->min_a[d][u] = (int8_t)mn;
            c->max_a[d][u] = (int8_t)mx;
        }
    }

    /* Precompute root (d == depth, u == max_nodes) prefix sums over lu for O(log U) binary search! */
    if (c->fast128_ok) {
        int cd = depth - 1;
        for (int a = 1; a <= CODEC_MAX_A; a++) {
            unsigned __int128 acc = 0;
            for (int lu = 0; lu < max_nodes; lu++) {
                int ru = max_nodes - 1 - lu;
                int l_min = c->min_a[cd][lu], l_max = c->max_a[cd][lu];
                int r_min = c->min_a[cd][ru], r_max = c->max_a[cd][ru];
                if (l_min <= l_max && r_min <= r_max) {
                    int la_lo = (a - r_max > l_min) ? (a - r_max) : l_min;
                    int la_hi = (a - r_min < l_max) ? (a - r_min) : l_max;
                    for (int la = la_lo; la <= la_hi; la++)
                        acc += c->shapes128[cd][lu][la] * c->shapes128[cd][ru][a - la];
                }
                c->root_lu_end[a][lu] = acc;
            }
        }
    }

    /* Positive compositions */
    c->comp[0][0] = u256_from_u64(1);
    c->comp128[0][0] = 1;
    for (int a = 1; a <= CODEC_MAX_A; a++) {
        for (int k = a; k <= total && k <= a * cap; k++) {
            u256_t sum = u256_zero();
            for (int dig = 1; dig <= cap && dig <= k; dig++)
                sum = u256_add(sum, c->comp[a - 1][k - dig]);
            c->comp[a][k] = sum;
            if (u256_fits_u128(sum)) c->comp128[a][k] = u256_to_u128(sum);
            else c->fast128_ok = 0;
        }
    }

    /* Blocks at u == max_nodes (fixed_nodes=true) */
    u256_t off = u256_zero();
    c->n_blocks = 0;
    for (int a = 1; a <= CODEC_MAX_A; a++) {
        u256_t sc = c->shapes[depth][max_nodes][a];
        u256_t cc = c->comp[a][total];
        if (!u256_is_zero(sc) && !u256_is_zero(cc)) {
            u256_t sz = u256_mul(sc, cc);
            c->blk_start[c->n_blocks] = off;
            c->blk_size[c->n_blocks]  = sz;
            off = u256_add(off, sz);
            c->blk_end[c->n_blocks]   = off;
            c->blk_a[c->n_blocks]     = a;
            c->n_blocks++;
        }
    }
    c->cardinality = off;
}

/* Pure 64-bit recursive support decoder for all subtrees d <= depth-1 (100% 1-cycle imulq + 1 hardware divq!) */
static void rank_codec_decode_support_u64(
    const rank_codec_t *c, int d, int u, int a, uint64_t rank, int index, int *pos_out, int *n_pos
) {
    if (a == 0) return;
    if (d == 0) { pos_out[(*n_pos)++] = index; return; }
    int cd = d - 1;
    int max_cu = (cd < 16) ? ((1 << cd) - 1) : c->max_nodes;
    int lu_lo = u - 1 - max_cu;
    if (lu_lo < 0) lu_lo = 0;
    int lu_hi = u - 1;
    if (lu_hi > max_cu) lu_hi = max_cu;

    for (int lu = lu_lo; lu <= lu_hi; lu++) {
        int ru = u - 1 - lu;
        int l_min = c->min_a[cd][lu], l_max = c->max_a[cd][lu];
        int r_min = c->min_a[cd][ru], r_max = c->max_a[cd][ru];
        if (l_min > l_max || r_min > r_max) continue;
        int la_lo = (a - r_max > l_min) ? (a - r_max) : l_min;
        int la_hi = (a - r_min < l_max) ? (a - r_min) : l_max;
        const uint64_t *sl = c->shapes64[cd][lu];
        const uint64_t *sr = c->shapes64[cd][ru];
        for (int la = la_lo; la <= la_hi; la++) {
            uint64_t nl = sl[la];
            uint64_t nr = sr[a - la];
            if (!nl || !nr) continue;
            uint64_t prod = nl * nr;
            if (rank < prod) {
                uint64_t lrank = rank / nr;
                uint64_t rrank = rank % nr;
                rank_codec_decode_support_u64(c, cd, lu, la, lrank, 2 * index,     pos_out, n_pos);
                rank_codec_decode_support_u64(c, cd, ru, a - la, rrank, 2 * index + 1, pos_out, n_pos);
                return;
            }
            rank -= prod;
        }
    }
}

/* Fast root (d == depth, u == max_nodes) binary-search + pure-64b child descent */
static void rank_codec_decode_support_root_fast(
    const rank_codec_t *c, int a, unsigned __int128 rank, int *pos_out, int *n_pos
) {
    int lo = 0, hi = c->max_nodes - 1;
    const unsigned __int128 *rend = c->root_lu_end[a];
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (rank < rend[mid]) hi = mid;
        else lo = mid + 1;
    }
    int lu = lo;
    if (lu > 0) rank -= rend[lu - 1];
    int ru = c->max_nodes - 1 - lu;
    int cd = c->depth - 1;
    int l_min = c->min_a[cd][lu], l_max = c->max_a[cd][lu];
    int r_min = c->min_a[cd][ru], r_max = c->max_a[cd][ru];
    int la_lo = (a - r_max > l_min) ? (a - r_max) : l_min;
    int la_hi = (a - r_min < l_max) ? (a - r_min) : l_max;
    const uint64_t *sl = c->shapes64[cd][lu];
    const uint64_t *sr = c->shapes64[cd][ru];
    for (int la = la_lo; la <= la_hi; la++) {
        uint64_t nl = sl[la];
        uint64_t nr = sr[a - la];
        if (!nl || !nr) continue;
        unsigned __int128 prod = (unsigned __int128)nl * (unsigned __int128)nr;
        if (rank < prod) {
            uint64_t lrank = (uint64_t)(rank / nr);
            uint64_t rrank = (uint64_t)(rank % nr);
            rank_codec_decode_support_u64(c, cd, lu, la, lrank, 0, pos_out, n_pos);
            rank_codec_decode_support_u64(c, cd, ru, a - la, rrank, 1, pos_out, n_pos);
            return;
        }
        rank -= prod;
    }
}

static void rank_codec_decode_support_u128(
    const rank_codec_t *c, int d, int u, int a, unsigned __int128 rank, int index, int *pos_out, int *n_pos
) {
    if (a == 0) return;
    if (d == 0) { pos_out[(*n_pos)++] = index; return; }
    int cd = d - 1;
    int max_cu = (cd < 16) ? ((1 << cd) - 1) : c->max_nodes;
    int lu_lo = u - 1 - max_cu;
    if (lu_lo < 0) lu_lo = 0;
    int lu_hi = u - 1;
    if (lu_hi > max_cu) lu_hi = max_cu;

    for (int lu = lu_lo; lu <= lu_hi; lu++) {
        int ru = u - 1 - lu;
        int l_min = c->min_a[cd][lu], l_max = c->max_a[cd][lu];
        int r_min = c->min_a[cd][ru], r_max = c->max_a[cd][ru];
        if (l_min > l_max || r_min > r_max) continue;
        int la_lo = l_min;
        if (a - r_max > la_lo) la_lo = a - r_max;
        int la_hi = l_max;
        if (a - r_min < la_hi) la_hi = a - r_min;
        const unsigned __int128 *sl = c->shapes128[cd][lu];
        const unsigned __int128 *sr = c->shapes128[cd][ru];
        for (int la = la_lo; la <= la_hi; la++) {
            int ra = a - la;
            unsigned __int128 nl = sl[la];
            unsigned __int128 nr = sr[ra];
            if (!nl || !nr) continue;
            unsigned __int128 prod = nl * nr;
            if (rank < prod) {
                unsigned __int128 lrank, rrank;
                if (nr <= (unsigned __int128)UINT64_MAX) {
                    uint64_t nr64 = (uint64_t)nr;
                    if (rank <= (unsigned __int128)UINT64_MAX) {
                        uint64_t r64 = (uint64_t)rank;
                        lrank = r64 / nr64;
                        rrank = r64 % nr64;
                    } else {
                        lrank = rank / nr64;
                        rrank = rank % nr64;
                    }
                } else {
                    lrank = rank / nr;
                    rrank = rank % nr;
                }
                rank_codec_decode_support_u128(c, cd, lu, la, lrank, 2 * index,     pos_out, n_pos);
                rank_codec_decode_support_u128(c, cd, ru, ra, rrank, 2 * index + 1, pos_out, n_pos);
                return;
            }
            rank -= prod;
        }
    }
}

static void rank_codec_decode_support(
    const rank_codec_t *c, int d, int u, int a, u256_t rank, int index, int *pos_out, int *n_pos
) {
    if (a == 0) return;
    if (d == 0) { pos_out[(*n_pos)++] = index; return; }
    for (int lu = 0; lu < u; lu++) {
        int ru = u - 1 - lu;
        for (int la = 0; la <= a; la++) {
            int ra = a - la;
            u256_t nl = c->shapes[d - 1][lu][la];
            u256_t nr = c->shapes[d - 1][ru][ra];
            if (u256_is_zero(nl) || u256_is_zero(nr)) continue;
            u256_t prod = u256_mul(nl, nr);
            if (u256_cmp(rank, prod) < 0) {
                u256_t lrank, rrank;
                u256_divmod(rank, nr, &lrank, &rrank);
                rank_codec_decode_support(c, d - 1, lu, la, lrank, 2 * index,     pos_out, n_pos);
                rank_codec_decode_support(c, d - 1, ru, ra, rrank, 2 * index + 1, pos_out, n_pos);
                return;
            }
            rank = u256_sub(rank, prod);
        }
    }
}

/* Decode 256-bit rank -> residuals[n_chains] (each in 0..cap, sum == total, exact max_nodes internal nodes) */
static int rank_codec_decode(const rank_codec_t *c, u256_t rank, uint8_t *residuals) {
    memset(residuals, 0, (size_t)c->n_chains);
    if (u256_cmp(rank, c->cardinality) >= 0) return 0;

    /* Binary search block bi where blk_start[bi] <= rank < blk_end[bi] */
    int lo = 0, hi = c->n_blocks - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (u256_cmp(rank, c->blk_end[mid]) < 0) hi = mid;
        else lo = mid + 1;
    }
    int bi = lo;
    int a = c->blk_a[bi];
    u256_t off = u256_sub(rank, c->blk_start[bi]);

    if (c->fast128_ok) {
        unsigned __int128 shape_rank, digit_rank;
        u256_divmod_u128(off, c->comp128[a][c->total], &shape_rank, &digit_rank);
        int positions[CODEC_MAX_A + 1], n_pos = 0;
        if (c->child64_ok) rank_codec_decode_support_root_fast(c, a, shape_rank, positions, &n_pos);
        else               rank_codec_decode_support_u128(c, c->depth, c->max_nodes, a, shape_rank, 0, positions, &n_pos);
        int remaining = c->total;
        for (int j = 0; j < n_pos; j++) {
            const unsigned __int128 *row = c->comp128[a - j - 1];
            int dig_lo = remaining - (a - j - 1) * c->cap;
            if (dig_lo < 1) dig_lo = 1;
            int dig_hi = remaining - (a - j - 1);
            if (dig_hi > c->cap) dig_hi = c->cap;
            for (int dig = dig_lo; dig <= dig_hi; dig++) {
                unsigned __int128 cnt = row[remaining - dig];
                if (digit_rank < cnt) {
                    residuals[positions[j]] = (uint8_t)dig;
                    remaining -= dig;
                    break;
                }
                digit_rank -= cnt;
            }
        }
        return 1;
    }

    u256_t cc = c->comp[a][c->total];
    u256_t shape_rank, digit_rank;
    u256_divmod(off, cc, &shape_rank, &digit_rank);
    int positions[CODEC_MAX_A + 1], n_pos = 0;
    rank_codec_decode_support(c, c->depth, c->max_nodes, a, shape_rank, 0, positions, &n_pos);
    int remaining = c->total;
    for (int j = 0; j < n_pos; j++) {
        for (int dig = 1; dig <= c->cap; dig++) {
            u256_t cnt = c->comp[a - j - 1][remaining - dig];
            if (u256_cmp(digit_rank, cnt) < 0) {
                residuals[positions[j]] = (uint8_t)dig;
                remaining -= dig;
                break;
            }
            digit_rank = u256_sub(digit_rank, cnt);
        }
    }
    return 1;
}

#endif
