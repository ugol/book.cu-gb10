NVCC       ?= nvcc
HIPCC      ?= hipcc
CXX        ?= c++
CUDA_ARCH  ?= sm_121
HIP_ARCH   ?= gfx1201
CUDAFLAGS  ?= -O3 -std=c++17
HIPFLAGS   ?= -O3 -std=c++17
CXXFLAGS   ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

.PHONY: all cuda hip test test-cuda test-hip bench-cuda bench-hip clean
all: cuda
cuda: 01_trial_cuda 02_wheel_cuda
hip: 01_trial_hip 02_wheel_hip

HEADERS := common.hpp gpu.hpp driver.hpp

01_trial_cuda: 01_trial/trial.cu $(HEADERS)
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@
02_wheel_cuda: 02_wheel/wheel.cu $(HEADERS)
	$(NVCC) $(CUDAFLAGS) -arch=$(CUDA_ARCH) $< -o $@
01_trial_hip: 01_trial/trial.cu $(HEADERS)
	$(HIPCC) $(HIPFLAGS) -x hip --offload-arch=$(HIP_ARCH) $< -o $@
02_wheel_hip: 02_wheel/wheel.cu $(HEADERS)
	$(HIPCC) $(HIPFLAGS) -x hip --offload-arch=$(HIP_ARCH) $< -o $@

host_test: host_test.cpp common.hpp
	$(CXX) $(CXXFLAGS) $< -o $@
test: host_test
	./host_test
test-cuda: cuda test
	./01_trial_cuda --test
	./02_wheel_cuda --test
test-hip: hip test
	./01_trial_hip --test
	./02_wheel_hip --test

N ?= 1000000000039
RUNS ?= 20
bench-cuda: cuda
	./01_trial_cuda $(N) $(RUNS)
	./02_wheel_cuda $(N) $(RUNS)
bench-hip: hip
	./01_trial_hip $(N) $(RUNS)
	./02_wheel_hip $(N) $(RUNS)

clean:
	rm -f 01_trial_cuda 02_wheel_cuda 01_trial_hip 02_wheel_hip host_test
