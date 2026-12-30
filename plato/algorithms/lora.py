"""Federated averaging tailored for LoRA adapters."""

from torch import Tensor
from torch.nn import Module

from plato.algorithms import fedavg
from plato.utils.huggingface import adapter_state, load_adapter_state


class Algorithm(fedavg.Algorithm):
    """FedAvg variant that exchanges only LoRA adapter weights."""

    def extract_weights(self, model: Module | None = None) -> dict[str, Tensor]:
        """Copy the adapter tensors for transport."""
        target = self.require_model() if model is None else model
        state = adapter_state(target, for_exchange=True)
        return {
            name: self._to_transport_tensor(tensor, name)
            for name, tensor in state.items()
        }

    def load_weights(self, weights: dict[str, Tensor]) -> None:
        """Load the adapter without replacing the frozen base."""
        load_adapter_state(self.require_model(), weights, for_exchange=True)
