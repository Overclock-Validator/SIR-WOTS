"""Compare A3's C block table and decoded ranks to the supplied independent Python ranker."""
import random
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[2]).resolve()))
from rank_codec import Codec, used_nodes

def main():
    r = Codec(7, 15, 125, 53, 164, fixed_nodes=True)
    limit = 1 << 164
    # Visit every admitted block edge, powers of two (including all limb carries),
    # and independent random points throughout the admitted rank interval.
    ranks = {0, 1, limit-1}
    for start, size, *_ in r.blocks:
        ranks.update(x for x in (start-1, start, start+size-1, start+size) if 0<=x<limit)
    for bit in range(164):
        ranks.update(x for x in (2**bit-1, 2**bit, 2**bit+1) if x<limit)
    rng = random.Random(0x00A3)
    ranks.update(rng.randrange(limit) for _ in range(1024))
    ranks = sorted(ranks)
    # SHAKE is read MSB first; the bottom 4 bits of the last byte are ignored.
    raw = b''.join(((x<<4) | rng.randrange(16)).to_bytes(21,'big') for x in ranks)
    output = subprocess.check_output([sys.argv[1]],input=raw).decode().splitlines()
    assert output.pop(0) == f'cardinality {r.cardinality:064x}'
    for start,size,_,a,_ in r.blocks:
        assert output.pop(0) == f'block {a} {start:064x} {size:064x}'
    assert len(output) == len(ranks)
    for x,line in zip(ranks,output):
        vector = [int(c,16) for c in line]
        assert r.encode(vector)==x and sum(vector)==125 and used_nodes(vector)==53
    print(f'codebook cardinality={r.cardinality}, admitted ranks={limit}, blocks={len(r.blocks)}')
    print(f'{len(ranks)} C-to-Python inverse rank checks passed; 125 chain steps and 53 parents throughout')
if __name__=='__main__':
    main()
