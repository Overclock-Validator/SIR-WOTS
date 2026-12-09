#!/usr/bin/env bash
set -euo pipefail

echo "================================================================================"
echo " Mithril Stateful PQ Auth vs Narya Ed25519 — Zen 5 (SHA-NI + AVX-512) Benchmark"
echo "================================================================================"
lscpu | grep -E "Model name|CPU\(s\)|Flags" | head -n 5 || true
echo ""

echo "[1/3] Compiling bench_stateful_auth.cpp with -O3 -march=native (enables SHA-NI + AVX-512)..."
g++ -O3 -std=c++20 -march=native -pthread bench_stateful_auth.cpp -lcrypto -o bench_stateful_auth

echo ""
echo "[2/3] Running Mithril Stateful PQ Auth (SHA-NI 2-way, AVX-512 16-way, AVX2 8-way)..."
echo "--- BACKEND: SHA-NI (2-way interleaved) ---"
./bench_stateful_auth --backend=shani
echo ""
echo "--- BACKEND: AVX-512 (16-way vpternlogd + vprord) ---"
./bench_stateful_auth --backend=avx512
echo ""
echo "--- BACKEND: AVX2 (8-way) ---"
./bench_stateful_auth --backend=avx2

if [ -d "narya-ed25519" ] && command -v go >/dev/null 2>&1; then
    echo ""
    echo "[3/3] Running Narya Ed25519 (1-core GOMAXPROCS=1, AVX-512 IFMA r51)..."
    (
        cd narya-ed25519
        GOMAXPROCS=1 go test -bench='BenchmarkVerify/(impl=narya-strict|impl=narya-cached)/msg=64$|BenchmarkVerifyBatch/impl=narya-batch/n=(1|4|8|16|32|64)/msg=64$' -benchtime=1s ./ed25519/ | tee /tmp/narya_zen5.out
        echo ""
        echo "--- Narya Ed25519 Summary (verifications / core / sec) ---"
        python3 -c '
import re
for line in open("/tmp/narya_zen5.out"):
    if not line.startswith("Benchmark"): continue
    m_us = re.search(r"([0-9.]+)\s+µs/sig", line)
    m_ns = re.search(r"([0-9.]+)\s+ns/op", line)
    name = line.split()[0]
    if m_us:
        us = float(m_us.group(1))
        print(f"  {name:<58} : {1e6/us:>10,.0f} sigs/core/sec ({us:.2f} us/sig)")
    elif m_ns:
        ns = float(m_ns.group(1))
        print(f"  {name:<58} : {1e9/ns:>10,.0f} sigs/core/sec ({ns/1000:.2f} us/sig)")
'
    )
else
    echo "[3/3] Skipping Narya Ed25519 (narya-ed25519 dir or go not found)"
fi
