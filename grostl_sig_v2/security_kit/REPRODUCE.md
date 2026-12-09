# Reproducing the A3 Mode B checks

The primary assessment and the two mathematical appendices are in this package. The prior subdirectory contains the earlier different-input proof and adaptive-disclosure derivation. The latest treatment and quantitative assumptions take precedence in Joint_SHA_and_Accounting.md. The experimental 68-public-call mode is outside the new tests.

Use Python 3, a C11 compiler with unsigned __int128, OpenSSL development headers and libcrypto. Unzip the original project-supplied mithril-codebase-phase3d-and-compact-sig.zip into the same directory as the assessment kit. Its SHA-256 is 66acab480deef9af7dbe8d48ced4476d7c1404242e0ed2636ef3dcc8f8ed4dd7. The original source files remain untouched. Run these commands from the extracted kit.

```sh
cc -O3 -march=native -std=c11 -I poh-wots-pq/grostl_sig_v2 full_tree_check.c -lcrypto -o check_full
./check_full
cc -O2 -std=c11 -I poh-wots-pq/grostl_sig_v2 codec_observe.c -o observe
python3 codec_check.py ./observe poh-wots-pq/msg_encoding_ref/alternatives/reference
python3 security_budget.py
python3 rank_model.py
```

The text logs record the expected deterministic outputs. The root and account belong to a fixed public test key. The full-tree run signs at eight monotonically increasing slots with public deterministic fixture salts, skipping all other slots. Salt generation and durable signing state are deliberately outside that test. The wallet root is checked by a different tree traversal using the same supplied hash backend. The codec test compares the C decoder to the Python encoder at every admitted block boundary, near powers of two and at deterministically sampled interior ranks.
