# MNIST Neural Network Examples

Progressive implementations of a two-layer MLP for MNIST digit classification,
from **chapter 4** of the book. The same network (input 784 -> hidden 256 ->
output 10) is rebuilt in Python, C, and CUDA so you can compare the host and
device code directly.

## Files

| File | Description |
|------|-------------|
| `v0.py` | Data preprocessing: downloads MNIST IDX files without torchvision and writes `data/*.bin` |
| `v1.py` | PyTorch CUDA reference implementation |
| `v2.py` | NumPy CPU implementation |
| `v3.c` | Single-threaded C implementation |
| `v4.cu` | Custom CUDA kernels |
| `v5.cu` | CUDA with cuBLAS for the matrix multiplications |

## Prerequisites

- NVIDIA GPU with CUDA support (for `v4`/`v5`)
- CUDA Toolkit and a C/C++ compiler
- Python with `numpy` for data preparation and `v2.py`; CUDA-enabled `torch` for `v1.py`

## Step 1: Prepare the data

The C and CUDA versions read the dataset from `data/*.bin`. Generate those files
once with the preprocessing script:

```bash
python v0.py
```

This downloads MNIST IDX files without torchvision and writes `X_train.bin`, `y_train.bin`,
`X_test.bin`, and `y_test.bin` into `data/`.

## Step 2: Build and run

```bash
# C version
gcc -O2 v3.c -o mnist_c -lm
./mnist_c

# CUDA version (custom kernels)
nvcc -O3 v4.cu -o mnist_cuda
./mnist_cuda

# CUDA version with cuBLAS
nvcc -O3 v5.cu -o mnist_cublas -lcublas
./mnist_cublas
```

The Python versions run directly:

```bash
python v1.py   # PyTorch CUDA
python v2.py   # NumPy CPU
```

## Hyperparameters

Defined at the top of `v3.c`/`v4.cu`/`v5.cu` and matching the book:

```c
#define INPUT_SIZE 784
#define HIDDEN_SIZE 256
#define OUTPUT_SIZE 10
#define BATCH_SIZE 8
#define EPOCHS 10
#define LEARNING_RATE 0.01
#define TRAIN_SIZE 10000
#define TEST_SIZE 10000
```

## DGX Spark / GB10 (SM121) validation

The dataset downloader `v0.py` requires NumPy and Python's standard
library, **not torchvision**. From the repository root, activate a
working Python 3.12 environment with CUDA-enabled AArch64 PyTorch:

```bash
source pyenv/bin/activate
cd 2_mnist
python v0.py
python v1.py    # PyTorch CUDA
python v2.py    # NumPy CPU
```

On 2026-12-19, `v1.py` completed all 10 CUDA/PyTorch epochs on
DGX Spark GB10: training loss **0.4070 → 0.0285** and **12.7 s**
reported end-to-end wall-clock duration. Individual Python host timers
are **not synchronized CUDA-event kernel times**. Subsequent user-run
validation confirmed v1–v5 completed their 10-epoch paths on GB10;
`v2.py` and `v3.c` are CPU-only implementations. See
[`COMPATIBILITY.md`](../COMPATIBILITY.md) for coverage and limitations.
