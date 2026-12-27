NVCC ?= nvcc
CXX ?= c++
ARCH ?= sm_121
NATIVE_ARCH ?= sm_121a
NVCC_FLAGS ?= -O3 -std=c++17 -lineinfo
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic
M ?= 8192
K ?= 8192
ITERS ?= 30

.PHONY: all native run sweep check cpu-test clean
all: gemv
gemv: bench.cu kernels.cuh native.cuh quant.h
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) -o $@ bench.cu
native: gemv-native
gemv-native: bench.cu kernels.cuh native.cuh quant.h
	$(NVCC) $(NVCC_FLAGS) -arch=$(NATIVE_ARCH) -DENABLE_MMA -o $@ bench.cu
run: gemv
	./gemv $(M) $(K) $(ITERS) all
sweep: gemv-native
	./gemv-native $(M) $(K) $(ITERS) sweep
cpu-test: test_quant
	./test_quant
test_quant: test_quant.cpp quant.h
	$(CXX) $(CXXFLAGS) -o $@ test_quant.cpp
check: cpu-test gemv gemv-native
	./gemv 17 64 2 all
	./gemv-native 17 64 2 all
	./gemv-native 129 192 2 all
	./gemv-native 513 1024 2 all
	./gemv-native 1025 512 2 sweep
clean:
	rm -f gemv gemv-native test_quant
