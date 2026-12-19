"""Download MNIST IDX files and convert them to the book's binary format.

Only NumPy and Python's standard library are required. No torchvision is needed.
Run from 2_mnist/: python v0.py
"""
from pathlib import Path
import gzip
import struct
from urllib.request import urlretrieve

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
BASE = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def load_idx(key, magic, dims):
    filename = FILES[key]
    archive = DATA / filename
    if not archive.exists():
        print(f"Downloading {filename}...", flush=True)
        urlretrieve(BASE + filename, archive)

    with gzip.open(archive, "rb") as f:
        header = f.read(4 * (1 + dims))
        if len(header) != 4 * (1 + dims):
            raise ValueError(f"{filename}: truncated IDX header")
        values = struct.unpack(">" + "I" * (1 + dims), header)
        if values[0] != magic:
            raise ValueError(f"{filename}: expected IDX magic {magic}, got {values[0]}")
        shape = values[1:]
        data = np.frombuffer(f.read(), dtype=np.uint8)
    expected = int(np.prod(shape))
    if data.size != expected:
        raise ValueError(f"{filename}: expected {expected} bytes, found {data.size}")
    return data.reshape(shape)


def main():
    DATA.mkdir(parents=True, exist_ok=True)

    train = load_idx("train_images", 2051, 3)
    y_train = load_idx("train_labels", 2049, 1)
    test = load_idx("test_images", 2051, 3)
    y_test = load_idx("test_labels", 2049, 1)

    if train.shape != (60000, 28, 28) or test.shape != (10000, 28, 28):
        raise ValueError("Unexpected MNIST image dimensions")
    if y_train.shape != (60000,) or y_test.shape != (10000,):
        raise ValueError("Unexpected MNIST label dimensions")
    if np.any(y_train > 9) or np.any(y_test > 9):
        raise ValueError("MNIST labels must be digits 0-9")

    # Preserve the float32 normalized images and int32 labels expected by v1-v5.
    (train.reshape(60000, 784).astype(np.float32) / np.float32(255.0)).tofile(DATA / "X_train.bin")
    y_train.astype(np.int32).tofile(DATA / "y_train.bin")
    (test.reshape(10000, 784).astype(np.float32) / np.float32(255.0)).tofile(DATA / "X_test.bin")
    y_test.astype(np.int32).tofile(DATA / "y_test.bin")

    (DATA / "metadata.txt").write_text(
        "Training samples: 60000\n"
        "Test samples: 10000\n"
        "Input dimensions: 784\n"
        "Number of classes: 10\n"
    )
    print(f"MNIST prepared in {DATA}")


if __name__ == "__main__":
    main()
