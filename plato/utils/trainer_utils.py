"""
The necessary tools used by trainers.
"""


def freeze_model(model, layer_names=None):
    """Freeze matching parameters and return only those changed by this call."""
    frozen_params = []
    if layer_names is not None:
        for name, param in model.named_parameters(remove_duplicate=False):
            if param.requires_grad and any(layer in name for layer in layer_names):
                param.requires_grad = False
                frozen_params.append(param)
    return frozen_params


def activate_model(model, layer_names=None):
    """Activate a part of the model."""
    if layer_names is not None:
        for name, param in model.named_parameters(remove_duplicate=False):
            if any(param_name in name for param_name in layer_names):
                param.requires_grad = True
