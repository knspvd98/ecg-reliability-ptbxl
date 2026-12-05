from __future__ import annotations

import torch


def _integrated_gradients_torch(
    model,
    inputs: torch.Tensor,
    target_class: int,
    steps: int = 32,
) -> torch.Tensor:
    """Exact midpoint Riemann-sum Integrated Gradients in pure PyTorch (zero baseline)."""
    steps = max(1, int(steps))
    baseline = torch.zeros_like(inputs)
    delta = inputs - baseline
    alphas = torch.linspace(0.5 / steps, 1.0 - 0.5 / steps, steps, device=inputs.device, dtype=inputs.dtype)
    grad_accum = torch.zeros_like(inputs)

    for alpha in alphas:
        scaled = (baseline + alpha * delta).detach().requires_grad_(True)
        logits = model(scaled)
        target_score = logits[:, int(target_class)].sum()
        grads = torch.autograd.grad(target_score, scaled, retain_graph=False, create_graph=False)[0]
        grad_accum = grad_accum + grads.detach()

    avg_grads = grad_accum / float(steps)
    return (delta * avg_grads).detach()


def compute_integrated_gradients(model, inputs: torch.Tensor, target_class: int, steps: int = 32) -> torch.Tensor:
    try:
        from captum.attr import IntegratedGradients
    except ImportError:
        return _integrated_gradients_torch(model, inputs, target_class=target_class, steps=steps)

    ig = IntegratedGradients(model)
    baseline = torch.zeros_like(inputs)
    attributions = ig.attribute(inputs, baselines=baseline, target=target_class, n_steps=steps)
    return attributions.detach()
