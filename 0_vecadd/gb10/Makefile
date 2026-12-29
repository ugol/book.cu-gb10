NVCC ?= nvcc
ARCH ?= sm_121
NVCC_FLAGS ?= -O2 -std=c++17 -arch=$(ARCH)

TARGETS := vecadd_managed vecadd_system vecadd_memory

.PHONY: all run bench check clean
all: $(TARGETS)

vecadd_managed: vecadd_managed.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

vecadd_system: vecadd_system.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

vecadd_memory: vecadd_memory.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

run: all
	./vecadd_managed
	./vecadd_system

# Keep the tiny teaching examples separate from the performance benchmark.
bench: vecadd_memory
	./vecadd_memory

check: vecadd_memory
	./vecadd_memory 1 1 1 all
	./vecadd_memory 257 2 3 all
	./vecadd_memory 1048579 3 3 reverse

clean:
	rm -f $(TARGETS)
