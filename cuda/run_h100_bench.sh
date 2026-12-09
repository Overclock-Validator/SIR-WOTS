#!/usr/bin/env bash
# ==============================================================================
# Mithril Automated H100 (sm_90) / Blackwell (sm_100/sm_120) Benchmark Suite
#
# Runs the complete 8-step validation & benchmarking sequence on NVIDIA hardware:
#   1. Hardware, driver, CUDA toolkit & SM identification
#   2. Isolated binary-field kernel benchmarks (GF(2^8..256), BMMA vs LOP3 vs LUT,
#      Dense-XY vs Regen-XY Stage 3A, RS32 NTT, 768B BLAKE3, 8-way FRI)
#   3. SASS inspection (cuobjdump + nvdisasm) confirming native BMMA/LOP3/IMAD.WIDE
#   4. Stage 1 Grøstl-P512 MMO witness + Stage 2 RS32 commitment (Dense & Regen)
#   5. Interoperable 8K differential verification vs 9950X CPU fixture
#   6. Scale sweep: 8K (RS16), 16K (RS17), 64K (RS19), 262K (RS21), 1M (RS23)
#
# Usage:
#   bash cuda/run_h100_bench.sh [sm_90|sm_100|sm_120] [iters]
# ==============================================================================
set -euo pipefail

ARCH="${1:-sm_90}"
ITERS="${2:-20}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$ROOT_DIR/experiments/logs"
mkdir -p "$LOG_DIR"
OUT_LOG="$LOG_DIR/mithril_gpu_${ARCH}_$(date -u +%Y%m%dT%H%M%SZ).log"

exec > >(tee -a "$OUT_LOG") 2>&1

echo "========================================================================"
echo "Mithril GPU Benchmark Suite — Target ARCH=$ARCH, ITERS=$ITERS"
echo "UTC Timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "========================================================================"

echo ""
echo "[STEP 1] Hardware & CUDA Environment Identification"
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv || true
nvcc --version

echo ""
echo "[STEP 2] Build & Host Algebra Self-Test"
make -C "$SCRIPT_DIR" test_cpu
make -C "$SCRIPT_DIR" bench_kernels prover ARCH="$ARCH"

echo ""
echo "[STEP 3] SASS Inspection (Native Instruction Confirmation)"
make -C "$SCRIPT_DIR" sass ARCH="$ARCH"
if command -v nvdisasm >/dev/null 2>&1; then
  nvcc -O3 -arch="$ARCH" -cubin "$SCRIPT_DIR/bench_bf_kernels.cu" -o "/tmp/bench_bf_${ARCH}.cubin"
  nvdisasm -c "/tmp/bench_bf_${ARCH}.cubin" > "$SCRIPT_DIR/bench_bf_${ARCH}.nvdisasm"
  echo "Saved nvdisasm control-flow disassembly to cuda/bench_bf_${ARCH}.nvdisasm"
fi

echo ""
echo "[STEP 4] Isolated Binary-Field, Stage 3A (Dense vs Regen), Stage 4 O2 & Stage 5 Benchmarks"
"$SCRIPT_DIR/bench_bf_kernels" --log-n=13 --iters="$ITERS"
"$SCRIPT_DIR/bench_bf_kernels" --log-n=16 --iters="$ITERS"
"$SCRIPT_DIR/bench_bf_kernels" --log-n=18 --iters="$ITERS"

echo ""
echo "[STEP 5] Interoperable 8K Differential Verification vs 9950X CPU Fixture (Fused vs Legacy Stage 2)"
if [[ -f "$ROOT_DIR/experiments/proofs/mithril_rs16_8k_diff.bin" ]]; then
  "$SCRIPT_DIR/mithril_gpu_prover" --diff="$ROOT_DIR/experiments/proofs/mithril_rs16_8k_diff.bin" --stage2=legacy --merkle=1lvl --iters="$ITERS"
  "$SCRIPT_DIR/mithril_gpu_prover" --diff="$ROOT_DIR/experiments/proofs/mithril_rs16_8k_diff.bin" --stage2=fused  --merkle=4lvl --iters="$ITERS"
else
  echo "WARN: experiments/proofs/mithril_rs16_8k_diff.bin not found; running synthetic 8K"
  "$SCRIPT_DIR/mithril_gpu_prover" --log-n=13 --stage2=fused --merkle=4lvl --iters="$ITERS"
fi

echo ""
echo "[STEP 6] Multi-Scale Prover Sweep (8K, 16K, 64K, 262K, 1M — Legacy vs Fused Stage 2, DENSE_XY vs REGEN_XY)"
for logn in 13 14 16 18 20; do
  "$SCRIPT_DIR/mithril_gpu_prover" --log-n="$logn" --stage2=legacy --merkle=1lvl --iters="$ITERS"
  "$SCRIPT_DIR/mithril_gpu_prover" --log-n="$logn" --stage2=fused  --merkle=4lvl --iters="$ITERS"
  "$SCRIPT_DIR/mithril_gpu_prover" --log-n="$logn" --stage2=fused  --merkle=4lvl --iters="$ITERS" --wit=regen
done

echo ""
echo "========================================================================"
echo "Benchmark complete. Full log saved to: $OUT_LOG"
echo "========================================================================"
