"""Exercise non-contiguous upstream gradients in custom CUDA training ops.

Run from 3_transformer/ after building custom_training_extension:
    python gradient_strides.py
"""
import sys
import torch

from wrapper.training import BatchedMatMul, MatMul

ATOL, RTOL = 1e-4, 1e-3


def check(label, op, baseline, a_shape, b_shape):
    torch.manual_seed(7)
    a = torch.randn(a_shape, device="cuda", requires_grad=True)
    b = torch.randn(b_shape, device="cuda", requires_grad=True)
    ac = a.detach().clone().requires_grad_()
    bc = b.detach().clone().requires_grad_()

    expected = baseline(a, b)
    actual = op(ac, bc)
    grad = torch.randn_like(expected).transpose(-1, -2).contiguous().transpose(-1, -2)
    assert grad.shape == expected.shape and not grad.is_contiguous()
    expected.backward(grad)
    actual.backward(grad)

    passed = True
    for name, reference, candidate in (
        ("output", expected, actual),
        ("grad A", a.grad, ac.grad),
        ("grad B", b.grad, bc.grad),
    ):
        error = (reference - candidate).abs().max().item()
        ok = torch.allclose(reference, candidate, atol=ATOL, rtol=RTOL)
        print(f"{'PASS' if ok else 'FAIL'} {label} {name}: max_abs={error:.6g}")
        passed &= ok
    return passed


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    tests = [
        check("matmul", MatMul(), torch.matmul, (8, 16), (16, 8)),
        check("batched matmul", BatchedMatMul(), torch.bmm, (2, 8, 16), (2, 16, 8)),
    ]
    return 0 if all(tests) else 1


if __name__ == "__main__":
    sys.exit(main())
