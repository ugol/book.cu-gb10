# MNIST Neural Network Examples

Progressive implementations of a two-layer MLP for MNIST digit classification,
from **chapter 4** of the book. The same network (input 784 -> hidden 256 ->
output 10) is rebuilt in Python, C, and CUDA so you can compare the host and
device code directly.

## Files

| File | Description |
|------|-------------|
| `v0.py` | Data preprocessing: downloads MNIST and writes `data/*.bin` |
| `v1.py` | NumPy reference implementation |
| `v2.py` | PyTorch implementation |
| `v3.c` | Single-threaded C implementation |
| `v4.cu` | Custom CUDA kernels |
| `v5.cu` | CUDA with cuBLAS for the matrix multiplications |

## Prerequisites

- NVIDIA GPU with CUDA support (for `v4`/`v5`)
- CUDA Toolkit and a C/C++ compiler
- Python with `torch` and `torchvision` (for the data prep and Python versions)

## DGX Spark / GB10 setup

From the repository root, activate the existing Python virtual environment and install the dependencies needed by the examples:

```bash
source pyenv/bin/activate
python -m pip install numpy matplotlib torchvision
python -c 'import numpy, torch, torchvision; print(numpy.__version__, torch.__version__, torchvision.__version__); print(torch.cuda.get_device_capability())'
```

**Important:** use a `torchvision` wheel compatible with the installed PyTorch wheel, CUDA/ARM64 platform, and Python version. The package manager might propose replacing the working custom GB10 PyTorch build; inspect the proposed install transaction before accepting. A version match is not guaranteed simply by running `pip install torchvision`.

The dataset preparation step below downloads MNIST and needs network access. The Python and CUDA training examples have not yet been validated on GB10.

## Step 1: Prepare the data

The C and CUDA versions read the dataset from `data/*.bin`. Generate those files
once with the preprocessing script:

```bash
python v0.py
```

This downloads MNIST via torchvision and writes `X_train.bin`, `y_train.bin`,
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
python v1.py   # NumPy
python v2.py   # PyTorch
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
