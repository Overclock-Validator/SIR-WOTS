ARCH ?= sm_90
NVCC ?= nvcc
CXX  ?= g++

NVCC_FLAGS = -O3 -arch=$(ARCH) -lineinfo -std=c++17 -Xptxas=-v
CXX_FLAGS  = -O3 -std=c++17 -Wall -Wextra -Wno-unknown-pragmas

.PHONY: all test_cpu bench_kernels prover sass clean

all: test_cpu

test_cpu: test_bf_cpu.cpp bf_arith.cuh rs32_commit.cuh mithril_config.h
	$(CXX) $(CXX_FLAGS) test_bf_cpu.cpp -o test_bf_cpu
	./test_bf_cpu

bench_kernels: bench_bf_kernels.cu bf_arith.cuh mithril_config.h
	$(NVCC) $(NVCC_FLAGS) bench_bf_kernels.cu -o bench_bf_kernels

prover: mithril_gpu_prover.cu bf_arith.cuh rs32_commit.cuh mithril_config.h
	$(NVCC) $(NVCC_FLAGS) mithril_gpu_prover.cu -o mithril_gpu_prover

sass: bench_kernels
	@echo "=== Checking SASS instruction mix for $(ARCH) ==="
	cuobjdump --dump-sass bench_bf_kernels > bench_bf_kernels_$(ARCH).sass
	@echo "BMMA count:      $$(grep -c 'BMMA' bench_bf_kernels_$(ARCH).sass || true)"
	@echo "LOP3 count:      $$(grep -c 'LOP3' bench_bf_kernels_$(ARCH).sass || true)"
	@echo "IMAD.WIDE count: $$(grep -c 'IMAD\.WIDE' bench_bf_kernels_$(ARCH).sass || true)"
	@echo "Saved full disassembly to bench_bf_kernels_$(ARCH).sass"

clean:
	rm -f test_bf_cpu bench_bf_kernels mithril_gpu_prover *.sass
