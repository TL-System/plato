"""Count trainable model parameters."""

import torch


def count_parameters(model: torch.nn.Module) -> int:
    """Print trainable parameter counts by name and return the total."""
    print(f"{'Modules':<32} {'Parameters':>12}")
    total_params = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        print(f"{name:<32} {params:>12}")
        total_params += params
    print(f"Total Trainable Params: {total_params}")
    return total_params
