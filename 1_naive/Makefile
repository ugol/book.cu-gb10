# CUDA Naive Neural Network Operations — chapter 3, DGX Spark build.
# Source directories (transpose/, gemm/, softmax/, etc.) share names with
# executables, so build into bin/ to avoid linker output collisions.

NVCC ?= nvcc
ARCH ?= sm_121
NVCC_FLAGS ?= -O2 -arch=$(ARCH) -I.
BIN_DIR ?= bin

TARGETS := vector_add matrix_add transpose gemm softmax conv1d conv2d maxpool2d
BINS := $(addprefix $(BIN_DIR)/,$(TARGETS))

.PHONY: all run clean help $(addprefix run_,$(TARGETS))
all: $(BINS)

$(BIN_DIR):
	mkdir -p $@

$(BIN_DIR)/vector_add: elementwise/vector_add.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/matrix_add: elementwise/matrix_add.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/transpose: transpose/transpose.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/gemm: gemm/gemm.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/softmax: softmax/softmax.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/conv1d: conv1d/conv1d.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/conv2d: conv2d/conv2d.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

$(BIN_DIR)/maxpool2d: maxpool2d/maxpool2d.cu common.h | $(BIN_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

run: all
	@set -e; for target in $(TARGETS); do \
	  echo "=== $$target ==="; \
	  ./$(BIN_DIR)/$$target; \
	done

$(addprefix run_,$(TARGETS)): run_%: $(BIN_DIR)/%
	./$(BIN_DIR)/$*

clean:
	rm -rf $(BIN_DIR)
	# Remove binaries from old builds only when regular files (never source dirs).
	@for target in $(TARGETS); do \
	  if [ -f "$$target" ]; then rm -f "$$target"; fi; \
	done

help:
	@echo 'make run | make run_gemm | make all | make clean'
	@echo 'Executables are in $(BIN_DIR)/; ARCH defaults to sm_121.'
