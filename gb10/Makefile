NVCC ?= nvcc
ARCH ?= sm_121
CXXFLAGS ?= -O2 -std=c++17

.PHONY: all info clean
all: device_info

device_info: device_info.cu
	$(NVCC) $(CXXFLAGS) -arch=$(ARCH) $< -o $@

info: device_info
	./device_info

clean:
	rm -f device_info
