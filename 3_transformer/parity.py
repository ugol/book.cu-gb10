"""Numerical parity check for the Chapter 5 Transformer training models.

Run from 3_transformer/ after building custom_training_extension:
    python parity.py

Copies every learnable parameter by semantic name (not state_dict order), then
compares identical inputs, intermediate forward activations, and gradients.
Nonzero exit status means a parity discrepancy; no training is performed.
"""
import sys

import torch
import torch.nn.functional as F

# train.py defines both models; __main__ guards its long training loops.
from train import CustomTransformer, PytorchTransformer, vocab_size, n_embd, n_layer

ATOL = 1e-4
RTOL = 1e-3
BATCH = 2
SEQUENCE = 8


def custom_name(name):
    """Map a PyTorch model parameter/module name to its custom counterpart."""
    if name.startswith("token_embedding_table"):
        name = name.replace("token_embedding_table", "token_embedding", 1)
    if name.startswith("position_embedding_table"):
        name = name.replace("position_embedding_table", "position_embedding", 1)
    name = name.replace(".ffwd.net.0.", ".ffwd.fc1.")
    name = name.replace(".ffwd.net.2.", ".ffwd.fc2.")
    # LayerNorm uses gamma/beta in the custom module; nn.LayerNorm uses weight/bias.
    if name.startswith("ln_f.") or ".ln1." in name or ".ln2." in name:
        name = name.replace(".weight", ".gamma").replace(".bias", ".beta")
    return name


def load_identical_parameters(reference, custom):
    src = dict(reference.named_parameters())
    dst = dict(custom.named_parameters())
    mapped = {custom_name(name): name for name in src}
    if len(mapped) != len(src):
        raise RuntimeError("Nonunique parameter-name mappings")
    missing = set(dst) - set(mapped)
    extra = set(mapped) - set(dst)
    if missing or extra:
        raise RuntimeError(f"Unmatched model parameters: missing={sorted(missing)}, extra={sorted(extra)}")
    with torch.no_grad():
        for dst_name, src_name in mapped.items():
            if src[src_name].shape != dst[dst_name].shape:
                raise RuntimeError(f"Shape mismatch: {src_name} -> {dst_name}")
            dst[dst_name].copy_(src[src_name])
    print(f"Copied {len(mapped)} parameter tensors ({sum(p.numel() for p in src.values()):,} scalars)")
    return mapped


def compare(label, baseline, candidate):
    if baseline.shape != candidate.shape:
        print(f"FAIL {label}: shape {tuple(baseline.shape)} != {tuple(candidate.shape)}")
        return False
    a = baseline.detach().float()
    b = candidate.detach().float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        print(f"FAIL {label}: non-finite tensor")
        return False
    diff = (a - b).abs()
    max_abs = diff.max().item()
    # Report the largest relative error separately; near-zero elements may be unstable.
    max_rel = (diff / a.abs().clamp_min(1e-6)).max().item()
    ok = torch.allclose(a, b, atol=ATOL, rtol=RTOL)
    print(f"{'PASS' if ok else 'FAIL'} {label:<48} max_abs={max_abs:.4g} max_rel={max_rel:.4g}")
    return ok


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for custom kernel parity testing")
    torch.manual_seed(42)
    reference = PytorchTransformer(vocab_size).cuda().eval()
    custom = CustomTransformer(vocab_size).cuda().eval()
    mapping = load_identical_parameters(reference, custom)

    # Hooks monitor equivalent outputs at each important boundary.
    ref_outputs = {}
    custom_outputs = {}
    handles = []

    def record(target, key):
        def hook(_module, _inputs, output):
            # All selected modules emit a single tensor.
            target[key] = output.detach().clone()
        return hook

    names = ["token_embedding_table", "position_embedding_table"]
    for i in range(n_layer):
        names.extend([
            f"blocks.{i}.ln1", f"blocks.{i}.sa",
            f"blocks.{i}.ln2", f"blocks.{i}.ffwd", f"blocks.{i}",
        ])
    names.extend(["ln_f", "lm_head"])

    ref_modules = dict(reference.named_modules())
    custom_modules = dict(custom.named_modules())
    for name in names:
        counterpart = custom_name(name)
        if name not in ref_modules or counterpart not in custom_modules:
            raise RuntimeError(f"Missing comparison module: {name} -> {counterpart}")
        handles.append(ref_modules[name].register_forward_hook(record(ref_outputs, name)))
        if name == "position_embedding_table":
            # Custom code calls positional embedding with indices shaped [1,T];
            # baseline uses [T]. Both broadcast identically after unsqueeze.
            def position_hook(_module, _inputs, output, key=name):
                custom_outputs[key] = output.detach().squeeze(0).clone()
            handles.append(custom_modules[counterpart].register_forward_hook(position_hook))
        else:
            handles.append(custom_modules[counterpart].register_forward_hook(record(custom_outputs, name)))

    torch.manual_seed(1337)
    x = torch.randint(0, vocab_size, (BATCH, SEQUENCE), device="cuda")
    y = torch.randint(0, vocab_size, (BATCH, SEQUENCE), device="cuda")

    reference.zero_grad(set_to_none=True)
    custom.zero_grad(set_to_none=True)
    ref_logits, _ = reference(x)
    custom_logits, _ = custom(x)
    ref_loss = F.cross_entropy(ref_logits.reshape(-1, vocab_size), y.reshape(-1))
    custom_loss = F.cross_entropy(custom_logits.reshape(-1, vocab_size), y.reshape(-1))

    for handle in handles:
        handle.remove()

    results = []
    print(f"\nForward activations (atol={ATOL}, rtol={RTOL}):")
    for name in names:
        results.append(compare(name, ref_outputs[name], custom_outputs[name]))
    results.append(compare("final logits", ref_logits, custom_logits))
    results.append(compare("cross entropy loss", ref_loss, custom_loss))

    print("\nBackward gradients:")
    ref_loss.backward()
    custom_loss.backward()
    src = dict(reference.named_parameters())
    dst = dict(custom.named_parameters())
    for dst_name, src_name in mapping.items():
        a = src[src_name].grad
        b = dst[dst_name].grad
        if a is None or b is None:
            print(f"FAIL gradient {src_name}: missing gradient (reference={a is None}, custom={b is None})")
            results.append(False)
        else:
            results.append(compare("grad " + src_name, a, b))

    print(f"\nParity: {sum(results)}/{len(results)} comparisons passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
