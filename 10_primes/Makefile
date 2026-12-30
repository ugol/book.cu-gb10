NVCC       ?= nvcc
HIPCC      ?= hipcc
CXX        ?= c++
CUDA_ARCH  ?= sm_121
HIP_ARCH   ?= gfx1201
CUDAFLAGS  ?= -O3 -std=c++17
HIPFLAGS   ?= -O3 -std=c++17
OMPFLAGS   ?= -fopenmp
CXXFLAGS   ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic

.PHONY: all cuda hip cpu test test-cpu test-schedules test-cuda test-hip bench-cpu bench-schedules bench-cuda bench-hip bench-all bench-all-hip clean
all: cuda
cuda: 01_trial_cuda 02_wheel_cuda
hip: 01_trial_hip 02_wheel_hip

HEADERS := common.hpp gpu.hpp driver.hpp benchmark.hpp
CPU_HEADERS := common.hpp benchmark.hpp
CPU_BINS := 01_trial_cpu 02_wheel_cpu 01_trial_omp 02_wheel_omp

cpu: $(CPU_BINS)

01_trial_cpu: cpu.cpp $(CPU_HEADERS)
	$(CXX) $(CXXFLAGS) -DWHEEL=0 $< -o $@
02_wheel_cpu: cpu.cpp $(CPU_HEADERS)
	$(CXX) $(CXXFLAGS) -DWHEEL=1 $< -o $@
01_trial_omp: cpu.cpp $(CPU_HEADERS) omp_schedule.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DWHEEL=0 $< -o $@
02_wheel_omp: cpu.cpp $(CPU_HEADERS) omp_schedule.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -DWHEEL=1 $< -o $@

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
test-cpu: cpu test
	./01_trial_cpu --test
	./02_wheel_cpu --test
	./01_trial_omp --test
	./02_wheel_omp --test
# Default weighted profile is the measured GB10 on nvidio. Override it
# on other hosts; OMP_PLACES=threads is useful on SMT systems.
FAST_CPUS ?= 5-9,15-19
CHUNKS ?= 4096
OMP_PROC_BIND ?= spread
OMP_PLACES ?= cores
OMP_BINS := 01_trial_omp 02_wheel_omp
SCHED_ENV = OMP_PROC_BIND="$(OMP_PROC_BIND)" OMP_PLACES="$(OMP_PLACES)"

schedule_test: schedule_test.cpp omp_schedule.hpp common.hpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@
test-schedules: $(OMP_BINS) schedule_test
	$(SCHED_ENV) PRIMES_SCHEDULE=weighted PRIMES_FAST_CPUS="$(FAST_CPUS)" ./schedule_test
	@set -e; for sched in static dynamic,7 guided,7; do \
	    for bin in $(OMP_BINS); do \
	        $(SCHED_ENV) PRIMES_SCHEDULE= OMP_SCHEDULE=$$sched ./$$bin --test; \
	    done; \
	done
	@set -e; for bin in $(OMP_BINS); do \
	    $(SCHED_ENV) PRIMES_SCHEDULE=weighted PRIMES_FAST_CPUS="$(FAST_CPUS)" ./$$bin --test; \
	done

test-cuda: cuda test
	./01_trial_cuda --test
	./02_wheel_cuda --test
test-hip: hip test
	./01_trial_hip --test
	./02_wheel_hip --test

N ?= 1000000000039
RUNS ?= 20
bench-cpu: cpu
	./01_trial_cpu $(N) $(RUNS)
	./02_wheel_cpu $(N) $(RUNS)
	./01_trial_omp $(N) $(RUNS)
	./02_wheel_omp $(N) $(RUNS)
bench-schedules: $(OMP_BINS)
	@set -e; for bin in $(OMP_BINS); do \
	    $(SCHED_ENV) PRIMES_SCHEDULE= OMP_SCHEDULE=static ./$$bin $(N) $(RUNS); \
	done
	@set -e; for policy in dynamic guided; do \
	    for chunk in $(CHUNKS); do \
	        for bin in $(OMP_BINS); do \
	            $(SCHED_ENV) PRIMES_SCHEDULE= OMP_SCHEDULE=$$policy,$$chunk ./$$bin $(N) $(RUNS); \
	        done; \
	    done; \
	done
	@set -e; for bin in $(OMP_BINS); do \
	    $(SCHED_ENV) PRIMES_SCHEDULE=weighted PRIMES_FAST_CPUS="$(FAST_CPUS)" ./$$bin $(N) $(RUNS); \
	done

bench-cuda: cuda
	./01_trial_cuda $(N) $(RUNS)
	./02_wheel_cuda $(N) $(RUNS)
bench-hip: hip
	./01_trial_hip $(N) $(RUNS)
	./02_wheel_hip $(N) $(RUNS)

bench-all: cpu cuda
	$(MAKE) bench-cpu
	$(MAKE) bench-cuda
bench-all-hip: cpu hip
	$(MAKE) bench-cpu
	$(MAKE) bench-hip

clean:
	rm -f 01_trial_cuda 02_wheel_cuda 01_trial_hip 02_wheel_hip host_test schedule_test $(CPU_BINS)
