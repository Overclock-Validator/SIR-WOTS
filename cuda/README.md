# Mithril CUDA Milestone 1 (Hopper `sm_90` / Portable `sm_100+`)

Parameterized binary-field GPU prover foundation built on top of our verified [`mithril_rs32.c`](../experiments/mithril_rs32.c) narrow-leaf (`768 B`) CPU reference.

## Quickstart

### 1. Verify Algebra Bit-Exact on Any Linux Host (No GPU Needed)
```bash
cd poh-wots-pq/cuda
make test_cpu
```

### 2. Run Isolated Kernel Benchmarks + SASS Verification on H100 (`sm_90`)
```bash
cd poh-wots-pq/cuda
make sass ARCH=sm_90
./bench_bf_kernels --log-n=18 --iters=20   # 262K scale
./bench_bf_kernels --log-n=16 --iters=20   # 64K scale
./bench_bf_kernels --log-n=13 --iters=20   # 8K scale
```

### 3. Cross-Verify Any Proof Against CPU Reference (`mithril_rs32`)
```bash
# On AVX-512 host:
./mithril_rs32_8k --verify-proof=experiments/proofs/mithril_rs16_8k_indep_radix448.bin
```

## Design Guarantees
- **Parameterized Security & Geometry ([`mithril_config.h`](mithril_config.h)):** Field width (`32 B` / `64 B`), digest width (`32 B` / `48 B` / `64 B`), `LOG_N ∈ {13,14,16,18,20}`, query count, PoW bits, ring-switch mode, and witness mode (`DENSE_XY` vs `REGEN_XY`) are explicit parameters. All proposed 128-bit PQ profiles remain explicitly labeled **PROVISIONAL** pending independent QROM analysis.
- **Explicit Experimental Comparators ([`bench_bf_kernels.cu`](bench_bf_kernels.cu)):** Benchmarks `GF(2^128)` Karatsuba vs Schoolbook, Hopper `sm_90` `b1` `AND+POPC` MMA vs `LOP3` vs Byte-LUT (with packing/sync), and Stage 3A `DENSE_XY` vs `REGEN_XY` side-by-side.
- **SASS Verification (`make sass`):** Verifies native `BMMA`, `LOP3`, and `IMAD.WIDE` emission on `sm_90` (and guards `b1` MMA strictly to `__CUDA_ARCH__ == 900` so Blackwell `sm_100`/`sm_120` never silently executes slow emulated `uint8` IMMA).
