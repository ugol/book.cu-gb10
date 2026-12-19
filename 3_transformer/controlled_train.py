"""Matched-initialization, matched-minibatch Transformer training comparison.

Run from 3_transformer/ after building the Chapter 5 CUDA extensions:
    python controlled_train.py --steps 20
    python controlled_train.py --steps 100 --check-every 10

Every step runs PyTorch and custom CUDA on the SAME minibatch. Their trainable
weights are identical at step 0. Both optimizers use the same AdamW parameters.

Times are synchronized end-to-end step times, excluding validation overhead,
and are not isolated CUDA kernel benchmarks. A nonzero exit means numerical
divergence beyond the specified tolerance.
"""
import argparse
import time

import torch

from parity import custom_name, load_identical_parameters
from train import CustomTransformer, PytorchTransformer, get_batch, vocab_size


def largest_error(reference, custom, mapping, kind, atol, rtol):
    """Report worst parameter discrepancy and how many tensors fail allclose."""
    src = dict(reference.named_parameters())
    dst = dict(custom.named_parameters())
    failures = 0
    worst_name = ""
    worst_abs = 0.0
    worst_ratio = 0.0
    for dst_name, src_name in mapping.items():
        a = src[src_name] if kind == "weights" else src[src_name].grad
        b = dst[dst_name] if kind == "weights" else dst[dst_name].grad
        if a is None or b is None:
            failures += 1
            worst_name = src_name + " (missing gradient)"
            continue
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            failures += 1
            worst_name = src_name + " (nonfinite)"
            continue
        error = (a - b).abs()
        max_abs = error.max().item()
        # Magnitude relative to the configured per-element tolerance, not
        # relative to tiny values where relative error becomes meaningless.
        ratio = (error / (atol + rtol * a.abs())).max().item()
        if ratio > worst_ratio:
            worst_ratio, worst_abs, worst_name = ratio, max_abs, src_name
        if ratio > 1:
            failures += 1
    return failures, worst_name, worst_abs, worst_ratio


def execute_step(model, optimizer, x, y):
    """Synchronize so timing covers device work rather than GPU launch latency."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    logits, loss = model(x, y)
    loss.backward()
    torch.cuda.synchronize()
    forward_backward_end = time.perf_counter()
    optimizer.step()
    torch.cuda.synchronize()
    end = time.perf_counter()
    return loss.item(), forward_backward_end - start, end - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--check-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-3)
    args = parser.parse_args()
    if args.steps < 1 or args.check_every < 1:
        parser.error("--steps and --check-every must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")

    torch.manual_seed(args.seed)
    reference = PytorchTransformer(vocab_size).cuda().train()
    custom = CustomTransformer(vocab_size).cuda().train()
    mapping = load_identical_parameters(reference, custom)
    ref_optimizer = torch.optim.AdamW(reference.parameters(), lr=3e-4)
    cuda_optimizer = torch.optim.AdamW(custom.parameters(), lr=3e-4)

    # Batches are generated ONCE, then reused for both model paths. Capturing
    # random sampling separately for each model would invalidate comparison.
    torch.manual_seed(args.seed + 1)
    batches = [get_batch("train") for _ in range(args.steps)]

    reference_total = 0.0
    custom_total = 0.0
    reference_fb = 0.0
    custom_fb = 0.0
    passed = True

    print(f"Controlled Transformer training: steps={args.steps}, batch=16, seq=64")
    print(f"Tolerance: atol={args.atol:g}, rtol={args.rtol:g}")
    print("Both models start from identical weights and consume identical batches.")
    print("Reported times include synchronized forward/backward/AdamW, not diagnostics.")
    print("step    torch_loss   custom_loss   diff      grad_fail   weight_fail")

    for index, (x, y) in enumerate(batches, 1):
        a_loss, a_fb, a_time = execute_step(reference, ref_optimizer, x, y)
        b_loss, b_fb, b_time = execute_step(custom, cuda_optimizer, x, y)
        reference_total += a_time
        custom_total += b_time
        reference_fb += a_fb
        custom_fb += b_fb

        check = index == 1 or index % args.check_every == 0 or index == args.steps
        if check:
            grad_fail, grad_name, grad_abs, grad_ratio = largest_error(
                reference, custom, mapping, "gradients", args.atol, args.rtol
            )
            weight_fail, weight_name, weight_abs, weight_ratio = largest_error(
                reference, custom, mapping, "weights", args.atol, args.rtol
            )
            loss_ok = abs(a_loss - b_loss) <= args.atol + args.rtol * abs(a_loss)
            ok = loss_ok and grad_fail == 0 and weight_fail == 0
            passed &= ok
            print(f"{index:>4d}  {a_loss:>12.6f}  {b_loss:>12.6f}  "
                  f"{abs(a_loss - b_loss):.2e}    {grad_fail:>5d}       {weight_fail:>5d}"
                  + ("  FAIL" if not ok else ""))
            if not ok:
                print(f"  worst gradient: {grad_name}, abs={grad_abs:.4g}, tolerance_ratio={grad_ratio:.4g}")
                print(f"  worst parameter: {weight_name}, abs={weight_abs:.4g}, tolerance_ratio={weight_ratio:.4g}")
                print("Stopping at first failed comparison.")
                break

    print("\nSynchronized accumulated step times:")
    print(f"  PyTorch:     {reference_total:.3f}s (forward+backward {reference_fb:.3f}s)")
    print(f"  Custom CUDA: {custom_total:.3f}s (forward+backward {custom_fb:.3f}s)")
    if custom_total:
        print(f"  PyTorch/custom elapsed-time ratio: {reference_total/custom_total:.3f}x")
    print(f"Controlled training parity: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
