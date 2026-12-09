#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "=== SirWOTS TURBO (29/25/302 498 B) — Zen 5 Benchmark ==="
lscpu | grep -E "Model name|CPU\(s\)|Flags" | head -n 5 || true
g++ -O3 -std=c++20 -march=native bench_sirwots_turbo.cpp -lcrypto -o bench_sirwots_turbo
echo ""
./bench_sirwots_turbo --backend=avx512
echo ""
./bench_sirwots_turbo --backend=shani
echo ""
./bench_sirwots_turbo --backend=avx2
