from __future__ import annotations

import torch


def _occlusion_torch(
    model,
    inputs: torch.Tensor,
    target_class: int,
    sliding_window_shapes: tuple[int, int] = (1, 50),
    strides: tuple[int, int] = (1, 25),
) -> torch.Tensor:
    """Sliding-window zero-baseline occlusion attribution in pure PyTorch."""
    win_l, win_t = int(sliding_window_shapes[0]), int(sliding_window_shapes[1])
    stride_l, stride_t = max(1, int(strides[0])), max(1, int(strides[1]))
    _, n_leads, n_samples = inputs.shape

    with torch.no_grad():
        base_score = model(inputs)[:, int(target_class)]
        accum = torch.zeros_like(inputs)
        counts = torch.zeros_like(inputs)

        lead_starts = list(range(0, max(1, n_leads - win_l + 1), stride_l))
        if lead_starts[-1] + win_l < n_leads:
            lead_starts.append(max(0, n_leads - win_l))
        time_starts = list(range(0, max(1, n_samples - win_t + 1), stride_t))
        if time_starts[-1] + win_t < n_samples:
            time_starts.append(max(0, n_samples - win_t))

        for l0 in lead_starts:
            l1 = min(n_leads, l0 + win_l)
            for t0 in time_starts:
                t1 = min(n_samples, t0 + win_t)
                occluded = inputs.clone()
                occluded[:, l0:l1, t0:t1] = 0.0
                delta = (base_score - model(occluded)[:, int(target_class)]).view(-1, 1, 1)
                accum[:, l0:l1, t0:t1] += delta
                counts[:, l0:l1, t0:t1] += 1.0

    return (accum / torch.clamp(counts, min=1.0)).detach()


def compute_occlusion(
    model,
    inputs: torch.Tensor,
    target_class: int,
    sliding_window_shapes: tuple[int, int] = (1, 50),
    strides: tuple[int, int] = (1, 25),
) -> torch.Tensor:
    try:
        from captum.attr import Occlusion
    except ImportError:
        return _occlusion_torch(
            model,
            inputs,
            target_class=target_class,
            sliding_window_shapes=sliding_window_shapes,
            strides=strides,
        )

    occlusion = Occlusion(model)
    attributions = occlusion.attribute(
        inputs,
        target=target_class,
        sliding_window_shapes=sliding_window_shapes,
        strides=strides,
    )
    return attributions.detach()
