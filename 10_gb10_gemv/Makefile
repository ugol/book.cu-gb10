NVCC ?= nvcc
CXX ?= c++
ARCH ?= sm_121
NATIVE_ARCH ?= sm_121a
NATIVE_COMPUTE ?= $(patsubst sm_%,compute_%,$(NATIVE_ARCH))
NVCC_FLAGS ?= -O3 -std=c++17 -lineinfo
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic
M ?= 8192
K ?= 8192
ITERS ?= 30

.PHONY: all native run sweep check check-generic layout layout-control layout-isolated cpu-test clean
all: gemv
gemv: bench.cu kernels.cuh native.cuh quant.h mma_layout.h Makefile
	$(NVCC) $(NVCC_FLAGS) -arch=$(ARCH) -o $@ bench.cu
native: gemv-native
gemv-native: bench.cu kernels.cuh native.cuh quant.h mma_layout.h Makefile
	# Avoid the additional generic PTX target implied by -arch=sm_121a.
	$(NVCC) $(NVCC_FLAGS) -gencode=arch=$(NATIVE_COMPUTE),code=$(NATIVE_ARCH) -DENABLE_MMA -o $@ bench.cu
run: gemv
	./gemv $(M) $(K) $(ITERS) all
sweep: gemv-native
	./gemv-native $(M) $(K) $(ITERS) sweep
layout: gemv-native
	./gemv-native $(M) $(K) $(ITERS) layout
layout-control: gemv-native
	./gemv-native $(M) $(K) $(ITERS) layout-control
layout-isolated: gemv-native
	./gemv-native $(M) $(K) $(ITERS) layout-isolated
	./gemv-native $(M) $(K) $(ITERS) layout-isolated-reverse
cpu-test: test_quant
	./test_quant
test_quant: test_quant.cpp quant.h mma_layout.h
	$(CXX) $(CXXFLAGS) -o $@ test_quant.cpp
check-generic: cpu-test gemv
	./gemv 17 64 2 all
	./gemv 129 192 2 all
check: check-generic gemv-native
	./gemv-native 17 64 2 all
	./gemv-native 129 192 2 all
	./gemv-native 513 1024 2 all
	./gemv-native 1025 512 2 sweep
	./gemv-native 33 192 2 layout
	./gemv-native 4097 512 2 layout
	./gemv-native 33 192 2 layout-control
	./gemv-native 33 192 2 layout-isolated
	./gemv-native 33 192 2 layout-isolated-reverse
clean:
	rm -f gemv gemv-native test_quant
