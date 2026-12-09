/* Standalone reproduction against the supplied grostl_sig_v2 source.
 * Deterministic public test fixtures only. Never fund a fixture account. */
#define main mithril_upstream_benchmark_main
#include "mithril_g512_sig.c"
#undef main

static int check_all_parents(const g512_wallet_t *w) {
    uint8_t stack[WALLET_HEIGHT + 1][25];
    unsigned long checked = 0;
    for (uint32_t leaf = 0; leaf < w->n_sub_leaves; ++leaf) {
        uint8_t current[25];
        memcpy(current, w->sub_tree + 25u * leaf, 25);
        uint32_t idx = leaf, level = 0;
        while (idx & 1u) {
            uint8_t parent[25];
            idx >>= 1;
            g512_hash_node(w->mode, MITHRIL_ROLE_WALLET, w->prof.profile_id, w->pub_seed,
                           0u, idx, level + 1, stack[level], current, parent, NULL, NULL);
            ++level;
            const uint8_t *expected = w->sub_tree + 25u * ((size_t)level * w->n_sub_leaves + idx);
            if (memcmp(parent, expected, 25) != 0) return 0;
            memcpy(current, parent, 25);
            ++checked;
        }
        memcpy(stack[level], current, 25);
    }
    return checked == w->n_sub_leaves - 1u && memcmp(stack[WALLET_HEIGHT], w->root, 25) == 0;
}

int main(void) {
    static rank_codec_t codec;
    uint8_t genesis[32] = {3}, sk[32], seed[24];
    for (unsigned i = 0; i < sizeof(sk); ++i) sk[i] = (uint8_t)(0x31u + i);
    for (unsigned i = 0; i < sizeof(seed); ++i) seed[i] = (uint8_t)(0x72u + i);
    const uint32_t selected[] = {0, 1, 63, 64, 16383, 16384, 32766, 32767};
    g512_wallet_t wallet;
    rank_codec_init(&codec, PROF_A3.depth, PROF_A3.cap, PROF_A3.K, PROF_A3.U, PROF_A3.rank_bits);
    wallet_init(&wallet, &PROF_A3, HASH_MODE_DM_EM_1PERM, sk, seed, WALLET_HEIGHT);
    if (wallet.n_sub_leaves != 32768 || !check_all_parents(&wallet)) return 1;
    puts("32768 genuine leaves; all 32767 wallet parents checked in streaming tree order; no synthetic siblings.");
    printf("root="); for (size_t i=0; i<25; ++i) printf("%02x", wallet.root[i]); puts("");
    printf("account="); for (size_t i=0; i<32; ++i) printf("%02x", wallet.account[i]); puts("");
    for (size_t k=0; k<sizeof(selected)/sizeof(selected[0]); ++k) {
        uint8_t msg[150]={0}, salt[32]={0}, auth[2048];
        uint32_t i=selected[k];
        put_be32(msg, i); put_be32(salt + 8, i);
        if (wallet.next_leaf > i) return 2;
        wallet.next_leaf = i; /* Burn skipped slots in this one-process test. */
        size_t n=wallet_sign(&wallet,&codec,genesis,msg,sizeof(msg),salt,auth);
        g512_witness_graph_t graph;
        int result=verify_authorization(&PROF_A3,HASH_MODE_DM_EM_1PERM,&codec,genesis,wallet.account,msg,sizeof(msg),auth,n,&graph);
        if (result || n!=1811 || graph.n_perms!=193 || get_be32(auth+1)!=i) return 3;
        printf("leaf=%u verified bytes=%zu private=%d\n",i,n,graph.n_perms);
    }
    if (wallet.next_leaf!=32768) return 4;
    wallet_free(&wallet);
    return 0;
}
