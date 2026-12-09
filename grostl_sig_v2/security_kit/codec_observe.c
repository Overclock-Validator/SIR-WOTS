#include "rank_codec_c.h"

static void show(u256_t value) {
    for (int i = 3; i >= 0; --i)
        printf("%016llx", (unsigned long long)value.w[i]);
}

int main(void) {
    static rank_codec_t codec;
    rank_codec_init(&codec, 7, 15, 125, 53, 164);
    printf("cardinality "); show(codec.cardinality); puts("");
    for (int i=0;i<codec.n_blocks;++i) {
        printf("block %d ",codec.blk_a[i]); show(codec.blk_start[i]); putchar(' ');
        show(codec.blk_size[i]); puts("");
    }
    uint8_t raw[21], v[128];
    while (fread(raw,1,sizeof(raw),stdin)==sizeof(raw)) {
        if (!rank_codec_decode(&codec, u256_from_msb_bits(raw,164), v)) return 1;
        for (size_t j=0; j<sizeof(v); ++j) printf("%x", v[j]);
        puts("");
    }
    return ferror(stdin) != 0;
}
