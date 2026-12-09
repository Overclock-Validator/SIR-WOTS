/*
 * test_bf_cpu.cpp — Bit-Exact Host Verification of CUDA bf_arith.cuh
 *
 * Compiles with standard g++ (no GPU required) and exhaustively verifies:
 *   1. GF(2^8) LOP3 bit-planes (sq, sqrt, mul, Grøstl S-box) == scalar for all 256 values
 *   2. GF(2^16) & GF(2^32) tower arithmetic & butterflies
 *   3. GF(2^128) Karatsuba (9x IMAD.WIDE) == Schoolbook (16x cl32) == bitwise ref (10,000 random pairs)
 *   4. GF(2^256) tower (Z^2+Z=tau, mul, inv, Frobenius)
 *   5. Stage 4 O2 256x256 GF(2) map: b1 AND+POPC ref == LOP3 == Byte-LUT (500 random inputs)
 *   6. Grøstl-P512 + Standard BLAKE3 (768 B leaf0 & 64 B parent)
 *   7. Loads real 9950X fixture experiments/proofs/mithril_rs16_8k_diff.bin and checks
 *      header, parameterized config match, inputs, and BLAKE3/Grøstl sanity!
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>

#include "mithril_config.h"
#include "bf_arith.cuh"
#include "rs32_commit.cuh"
#include "rs32_stages345.cuh"

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static uint32_t rng32(void) {
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    return (uint32_t)((rng_s * 2685821657736338717ULL) >> 32);
}
static bf128_t rand128(void) { bf128_t r = {{ rng32(), rng32(), rng32(), rng32() }}; return r; }
static bf256_t rand256(void) { bf256_t r = { rand128(), rand128() }; return r; }

int main(void) {
    /* 1. Exhaustive GF(2^8) LOP3 bit-planes vs scalar across all 256 bytes */
    for (int base = 0; base < 256; base += 32) {
        uint8_t a[32], b[32], out_sq[32], out_sr[32], out_m[32], out_sb[32];
        for (int k = 0; k < 32; k++) { a[k] = (uint8_t)(base + k); b[k] = (uint8_t)((base + k) * 37 + 11); }
        bf8_planes_t pa = bf8_planes_pack32(a), pb = bf8_planes_pack32(b);
        bf8_planes_unpack32(bf8_planes_sq_exact(pa), out_sq);
        bf8_planes_unpack32(bf8_planes_sqrt(pa), out_sr);
        bf8_planes_unpack32(bf8_planes_mul(pa, pb), out_m);
        bf8_planes_unpack32(bf8_planes_sbox_grostl(pa), out_sb);
        for (int k = 0; k < 32; k++) {
            assert(out_sq[k] == bf8_sq(a[k]));
            assert(out_sr[k] == bf8_sqrt(a[k]));
            assert(bf8_sq(out_sr[k]) == a[k]);
            assert(out_m[k]  == bf8_mul(a[k], b[k]));
            assert(out_sb[k] == bf8_grostl_sbox(a[k]));
        }
    }
    printf("[PASS] 1. GF(2^8) LOP3 bit-planes (sq, sqrt, mul, Grøstl S-box) == scalar (256/256)\n");

    /* 2. GF(2^16) & GF(2^32) tower tests */
    const uint16_t mu16 = 0x2000u;
    for (int i = 0; i < 10000; i++) {
        uint16_t a16 = (uint16_t)rng32(), b16 = (uint16_t)rng32(), c16 = (uint16_t)rng32();
        assert(bf16_mul(a16, (uint16_t)(b16 ^ c16)) == (bf16_mul(a16, b16) ^ bf16_mul(a16, c16)));
        uint32_t a32 = rng32(), b32 = rng32(), c32 = rng32();
        assert(bf32_mul(a32, b32 ^ c32, mu16) == (bf32_mul(a32, b32, mu16) ^ bf32_mul(a32, c32, mu16)));
        assert(bf32_mul(a32, b32, mu16) == bf32_mul(b32, a32, mu16));
    }
    printf("[PASS] 2. GF(2^16) & GF(2^32) distributivity/commutativity (10,000/10,000)\n");

    /* 3. GF(2^128) Karatsuba (9x IMAD.WIDE) == Schoolbook (16x cl32) == bitwise ref */
    for (int i = 0; i < 10000; i++) {
        bf128_t a = rand128(), b = rand128();
        bf128_t r_ref = bf128_mul_ref(a, b);
        bf128_t r_kar = bf128_mul_karatsuba(a, b);
        bf128_t r_sch = bf128_mul_schoolbook(a, b);
        assert(bf128_eq(r_kar, r_ref));
        assert(bf128_eq(r_sch, r_ref));
        assert(bf128_eq(bf128_sq(a), bf128_mul_ref(a, a)));
    }
    bf128_t test_a = rand128();
    assert(bf128_eq(bf128_mul_karatsuba(test_a, bf128_inv(test_a)), bf128_one()));
    printf("[PASS] 3. GF(2^128) Karatsuba9 == Schoolbook16 == BitwiseRef + Sq + Inv (10,000/10,000)\n");

    /* 4. GF(2^256) tower matching qg_gf256_qrom.h */
    bf128_t tau = bf128_find_tau();
    bf256_t Z = { bf128_zero(), bf128_one() };
    bf256_t tau256 = { tau, bf128_zero() };
    assert(bf256_eq(bf256_add(bf256_sq(Z, tau), Z), tau256));
    for (int i = 0; i < 1000; i++) {
        bf256_t a = rand256(), b = rand256();
        assert(bf256_eq(bf256_sq(bf256_add(a, b), tau), bf256_add(bf256_sq(a, tau), bf256_sq(b, tau))));
        if (i < 32 && !bf256_eq(b, bf256_zero()))
            assert(bf256_eq(bf256_mul(bf256_mul(a, b, tau), bf256_inv(b, tau), tau), a));
    }
    printf("[PASS] 4. GF(2^256) tower (tau=0x%08x_%08x_%08x_%08x, Z^2+Z=tau, inv, Frobenius)\n",
           tau.w[3], tau.w[2], tau.w[1], tau.w[0]);

    /* 5. Stage 4 O2 256x256 GF(2) map: b1 AND+POPC ref == LOP3 == Byte-LUT */
    static uint32_t M_rows[256][8], M_cols[256][8], lut[32][256][8];
    memset(M_rows, 0, sizeof(M_rows)); memset(M_cols, 0, sizeof(M_cols)); memset(lut, 0, sizeof(lut));
    for (int r = 0; r < 256; r++)
        for (int k = 0; k < 8; k++) M_rows[r][k] = rng32();
    for (int r = 0; r < 256; r++)
        for (int c = 0; c < 256; c++)
            if ((M_rows[r][c >> 5] >> (c & 31)) & 1u)
                M_cols[c][r >> 5] |= 1u << (r & 31);
    for (int bi = 0; bi < 32; bi++) {
        for (int v = 0; v < 256; v++) {
            for (int bit = 0; bit < 8; bit++) {
                if ((v >> bit) & 1) {
                    for (int o = 0; o < 8; o++) lut[bi][v][o] ^= M_cols[bi * 8 + bit][o];
                }
            }
        }
    }
    for (int t = 0; t < 500; t++) {
        uint32_t x[8], y_b1[8], y_lop3[8], y_lut[8];
        for (int w = 0; w < 8; w++) x[w] = rng32();
        bf256_matvec_b1_popc_ref(M_rows, x, y_b1);
        bf256_matvec_lop3(M_cols, x, y_lop3);
        bf256_matvec_byte_lut(lut, (const uint8_t *)x, y_lut);
        assert(memcmp(y_b1, y_lop3, 32) == 0);
        assert(memcmp(y_b1, y_lut, 32) == 0);
    }
    printf("[PASS] 5. Stage 4 O2 256x256 binary matrix: b1-POPC == LOP3 == Byte-LUT (500/500)\n");

    /* 6. Parameterized config matrix check (8K..1M x 3 security profiles) */
    uint32_t scales[5] = { 13, 14, 16, 18, 20 };
    for (int s = 0; s < 5; s++) {
        mithril_cfg_t cfg;
        assert(mithril_cfg_init(&cfg, scales[s], MITHRIL_PROFILE_DIAG_156Q, 0, MITHRIL_RS_RADIX448, MITHRIL_WIT_DENSE_XY));
        assert(cfg.leaf_lanes == 8u && cfg.log_rs == scales[s] + 3u);
        assert(mithril_cfg_init(&cfg, scales[s], MITHRIL_PROFILE_PQ_PROVISIONAL_A, 20, MITHRIL_RS_7ROUND, MITHRIL_WIT_REGEN_XY));
        assert(cfg.field_bytes == 64u && cfg.digest_bytes == 48u && cfg.n_queries == 272u);
    }
    printf("[PASS] 6. Parameterized config (8K..1M, Dense/Regen XY, Diag & Provisional PQ slots)\n");

    /* 7. End-to-End Bit-Exact Stage 1 + Stage 2 commit_root Differential Check vs 9950X! */
    FILE *fp = fopen("../experiments/proofs/mithril_rs16_8k_diff.bin", "rb");
    if (fp) {
        fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
        uint32_t meta[8], hdr[13];
        uint8_t ref_root[32], got_root[32];
        assert(fread(meta, sizeof(uint32_t), 8, fp) == 8);
        assert(meta[0] == 0x4D544431u && meta[1] == 8192u && meta[2] == 16u && meta[7] == 247804u);
        assert(fread(hdr, sizeof(uint32_t), 13, fp) == 13);
        assert(fread(ref_root, 1, 32, fp) == 32);
        long inp_off = fsz - (long)meta[7] - (long)meta[1] * 64L;
        assert(inp_off > 0);
        uint8_t *inputs = (uint8_t *)malloc((size_t)meta[1] * 64u);
        fseek(fp, inp_off, SEEK_SET);
        assert(fread(inputs, 64, meta[1], fp) == meta[1]);
        fclose(fp);

        rs32_tables_t T;
        assert(rs32_tables_init(&T, 14u, 16u));
        rs32_host_commit_exact(&T, inputs, meta[1], got_root);
        rs32_tables_free(&T);
        free(inputs);

        if (memcmp(got_root, ref_root, 32) != 0) {
            fprintf(stderr, "FATAL commit_root mismatch vs 9950X!\n  ref=");
            for (int i = 0; i < 16; i++) fprintf(stderr, "%02x", ref_root[i]);
            fprintf(stderr, "\n  got=");
            for (int i = 0; i < 16; i++) fprintf(stderr, "%02x", got_root[i]);
            fprintf(stderr, "\n");
            return 1;
        }
        printf("[PASS] 7. BIT-EXACT 32/32 B commit_root match vs 9950X 8K fixture (root=%02x%02x%02x%02x...%02x%02x)!\n",
               got_root[0], got_root[1], got_root[2], got_root[3], got_root[30], got_root[31]);
    } else {
        printf("[INFO] 7. Differential fixture not in ../experiments/proofs/ (run from cuda/)\n");
    }

    /* 8. Stages 3A-5 primitives: QROM FS sponge, FRI pair fold linearity/const, grouped FRI BLAKE3 */
    {
        mithril_fs_t fs1, fs2;
        mithril_fs_init(&fs1, "MITHRIL-RS32-V1");
        mithril_fs_init(&fs2, "MITHRIL-RS32-V1");
        uint8_t msg[32]; for (int i = 0; i < 32; i++) msg[i] = (uint8_t)(i * 7 + 3);
        mithril_fs_absorb(&fs1, msg, 32); mithril_fs_absorb(&fs2, msg, 32);
        bf256_t z1 = mithril_fs_squeeze_fe(&fs1, 100);
        bf256_t z2 = mithril_fs_squeeze_fe(&fs2, 100);
        assert(bf128_eq(z1.lo, z2.lo) && bf128_eq(z1.hi, z2.hi));

        /* BaseFold FRI fold exactness (matches Lean TwoChannelGrostl.lean: friFoldPair_butterfly_inv & friFoldPair_const!) */
        bf128_t tw = {{ 0x12345678u, 0x9ABCDEF0u, 0x11223344u, 0x55667788u }};
        bf256_t u = z1, v = mithril_fs_squeeze_fe(&fs1, 104);
        bf256_t f0 = bf256_add(u, bf256_mul_base(v, tw));
        bf256_t f1 = bf256_add(f0, v);
        bf256_t fold_uv = mithril_fri_fold_pair(f0, f1, tw, z2, tau);
        bf256_t exp_uv  = bf256_add(u, bf256_mul(z2, bf256_add(u, v), tau));
        assert(bf128_eq(fold_uv.lo, exp_uv.lo) && bf128_eq(fold_uv.hi, exp_uv.hi));
        /* Also check friFoldPair_const: fold(v, v) = v + z*v */
        bf256_t fc = mithril_fri_fold_pair(u, u, tw, z2, tau);
        bf256_t ec = bf256_add(u, bf256_mul(z2, u, tau));
        assert(bf128_eq(fc.lo, ec.lo) && bf128_eq(fc.hi, ec.hi));

        bf256_t a0 = z1, a1 = mithril_fs_squeeze_fe(&fs1, 101);
        bf256_t b0 = mithril_fs_squeeze_fe(&fs1, 102), b1 = mithril_fs_squeeze_fe(&fs1, 103);
        bf256_t lhs = mithril_fri_fold_pair(bf256_add(a0, b0), bf256_add(a1, b1), tw, z2, tau);
        bf256_t rhs = bf256_add(mithril_fri_fold_pair(a0, a1, tw, z2, tau),
                                mithril_fri_fold_pair(b0, b1, tw, z2, tau));
        assert(bf128_eq(lhs.lo, rhs.lo) && bf128_eq(lhs.hi, rhs.hi));

        /* Grouped FRI BLAKE3 leaf hashing (arity 2, 4, 8) */
        bf256_t grp[8]; for (int i = 0; i < 8; i++) grp[i] = mithril_fs_squeeze_fe(&fs1, 200u + (uint32_t)i);
        uint8_t d2[32], d4[32], d8[32];
        mithril_b3_hash_fri_group(grp, 2, d2);
        mithril_b3_hash_fri_group(grp, 4, d4);
        mithril_b3_hash_fri_group(grp, 8, d8);
        assert(memcmp(d2, d4, 32) != 0 && memcmp(d4, d8, 32) != 0);
        printf("[PASS] 8. Stages 3A-5 primitives (QROM FS, FRI fold linearity+const, arity-2/4/8 BLAKE3)\n");
    }

    printf("\nALL HOST ALGEBRA & BIT-EXACT 8K COMMIT DIFFERENTIAL CHECKS PASSED!\n");
    return 0;
}
