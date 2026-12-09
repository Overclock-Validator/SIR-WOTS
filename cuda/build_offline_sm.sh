#!/usr/bin/env bash
# ============================================================================
# Mithril Offline CUDA Multi-Architecture Build & SASS/Register Audit Harness
#
# Strict exit-status discipline:
#   - Uses `set -euo pipefail` throughout.
#   - NEVER pipes `nvcc` directly into `grep` (which would mask compile errors).
#   - Captures complete `ptxas -v` output and `cuobjdump --dump-sass` listings
#     into cuda/logs/ for sm_90 (Hopper), sm_100 (Blackwell DC), sm_120 (Blackwell).
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

CU13_DEFAULT="${HOME}/.venv_cuda13/lib/python3.12/site-packages/nvidia/cu13"
if [[ -z "${CUDA_HOME:-}" && -d "$CU13_DEFAULT" ]]; then
    export CUDA_HOME="$CU13_DEFAULT"
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
fi

NVCC="$(command -v nvcc)"
CUOBJDUMP="$(command -v cuobjdump)"
echo "Using nvcc: $NVCC"
"$NVCC" --version | tail -n 2

ARCHS=("sm_90" "sm_100" "sm_120")
TARGETS=("bench_bf_kernels" "pro1_contraction_kernels" "mithril_gpu_prover")

for arch in "${ARCHS[@]}"; do
    for tgt in "${TARGETS[@]}"; do
        src="$SCRIPT_DIR/${tgt}.cu"
        obj="/tmp/${tgt}_${arch}.o"
        ptx_log="$LOG_DIR/${tgt}_${arch}_ptxas.log"
        sass_log="$LOG_DIR/${tgt}_${arch}_sass.txt"

        echo "[BUILD] ${tgt}.cu -> ${arch} (strict exit check)..."
        "$NVCC" -O3 -std=c++17 -arch="$arch" -c "$src" -o "$obj" \
            -I"$SCRIPT_DIR" -I"$SCRIPT_DIR/.." \
            -Xptxas="-v" 2>&1 | tee "$ptx_log" >/dev/null
        # pipefail ensures any non-zero nvcc exit aborts immediately!

        "$CUOBJDUMP" --dump-sass "$obj" > "$sass_log"
        rm -f "$obj"
    done
done

echo ""
echo "=== Summary: Registers, Spills, and Static SASS Instruction Counts ==="
python3 - "$LOG_DIR" <<'PYEOF'
import os, re, sys

log_dir = sys.argv[1]
for tgt in ["bench_bf_kernels", "pro1_contraction_kernels", "mithril_gpu_prover"]:
    print(f"\n--- {tgt}.cu ---")
    print(f"{'Arch':<7} {'Kernel':<34} {'Regs':>5} {'SpillSt':>8} {'SpillLd':>8} {'SMEM':>7} {'SASS_Ins':>9} {'EstOcc%':>8}")
    for arch in ["sm_90", "sm_100", "sm_120"]:
        ptx_path = os.path.join(log_dir, f"{tgt}_{arch}_ptxas.log")
        sass_path = os.path.join(log_dir, f"{tgt}_{arch}_sass.txt")
        with open(ptx_path) as f:
            ptx = f.read()
        with open(sass_path) as f:
            sass = f.read()

        # Count SASS instructions per function
        sass_counts = {}
        cur_fn = None
        for line in sass.splitlines():
            m = re.search(r'Function\s*:\s*(\S+)', line)
            if m:
                cur_fn = m.group(1)
                sass_counts[cur_fn] = 0
            elif cur_fn and re.match(r'\s*/\*[0-9a-fA-F]+\*/', line):
                sass_counts[cur_fn] += 1

        # Parse ptxas -v blocks
        blocks = re.split(r"ptxas info\s*:\s*Compiling entry function\s+'", ptx)[1:]
        for blk in blocks:
            m_name = re.match(r"([^']+)'", blk)
            if not m_name:
                continue
            mangled = m_name.group(1)
            # Extract short kernel name
            m_short = re.search(r'(k_[A-Za-z0-9_]+)', mangled)
            short = m_short.group(1) if m_short else mangled[:32]
            m_reg = re.search(r'Used\s+(\d+)\s+registers', blk)
            regs = int(m_reg.group(1)) if m_reg else 0
            m_sp = re.search(r'(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads', blk)
            sp_st = int(m_sp.group(1)) if m_sp else 0
            sp_ld = int(m_sp.group(2)) if m_sp else 0
            m_sm = re.search(r'(\d+)\s+bytes smem', blk)
            smem = int(m_sm.group(1)) if m_sm else 0
            # Hopper/Blackwell theoretical warp occupancy (65536 regs/SM, 256 threads/block = 8 warps, max 64 warps/SM)
            # Register allocation granularity: 256 regs per warp-block; simplified upper bound:
            if regs > 0:
                warps_per_sm = min(64, (65536 // (regs * 32)) // 4 * 4)
                occ = 100.0 * warps_per_sm / 64.0
            else:
                occ = 0.0
            ins = sass_counts.get(mangled, 0)
            print(f"{arch:<7} {short:<34} {regs:>5} {sp_st:>8} {sp_ld:>8} {smem:>7} {ins:>9} {occ:>7.1f}%")
PYEOF
echo ""
echo "[PASS] Offline CUDA builds & SASS/ptxas audits saved in $LOG_DIR"
