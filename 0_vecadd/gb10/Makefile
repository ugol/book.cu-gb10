NVCC ?= nvcc
ARCH ?= sm_121
NVCC_FLAGS ?= -O2 -std=c++17 -arch=$(ARCH)

TARGETS := vecadd_managed vecadd_system

.PHONY: all run clean
all: $(TARGETS)

vecadd_managed: vecadd_managed.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

vecadd_system: vecadd_system.cu
	$(NVCC) $(NVCC_FLAGS) $< -o $@

run: all
	./vecadd_managed
	./vecadd_system

clean:
	rm -f $(TARGETS)
