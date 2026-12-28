"""
FedMos Strategy Implementation

Reference:
Wang, X., Chen, Y., Li, Y., Liao, X., Jin, H., & Li, B. (2023).
"FedMoS: Taming Client Drift in Federated Learning with Double Momentum and Adaptive Selection."
IEEE INFOCOM 2023.

Paper: https://ieeexplore.ieee.org/document/10228957
Source code: https://github.com/Distributed-Learning-Networking-Group/FedMoS

The client estimates its update direction from two gradients on the same
minibatch (Eq. 3). Server momentum and adaptive selection are separate.
"""

import copy
from collections.abc import Callable
from typing import Any, overload

import torch
import torch.nn as nn
from torch.optim import Optimizer

from plato.config import Config
from plato.trainers.strategies.base import (
    ModelUpdateStrategy,
    OptimizerStrategy,
    TrainingContext,
    TrainingStepStrategy,
)


class FedMosOptimizer(Optimizer):
    """FedMoS client optimizer with a local gradient estimator and proximal pull."""

    def __init__(
        self,
        params,
        lr: float = 0.01,
        a: float = 0.9,
        mu: float = 0.9,
        weight_decay: float = 0,
    ):
        """
        Initialize FedMos optimizer.

        Args:
            params: Iterable of parameters to optimize
            lr: Learning rate
            a: Local momentum coefficient
            mu: Proximal coefficient
            weight_decay: Weight decay coefficient
        """
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if a < 0.0 or a > 1.0:
            raise ValueError(f"Invalid local momentum value: {a}")
        if mu < 0.0 or mu > 1.0:
            raise ValueError(f"Invalid proximal coefficient: {mu}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, a=a, mu=mu, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def update_momentum(
        self, previous_gradients: dict[torch.Tensor, torch.Tensor | None] | None = None
    ) -> None:
        """Apply Eq. (3) using the previous weights' gradient on this batch."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                previous = previous_gradients.get(p) if previous_gradients else None
                if previous is None or "momentum_buffer" not in state:
                    state["momentum_buffer"] = p.grad.clone()
                else:
                    momentum = state["momentum_buffer"]
                    momentum.sub_(previous).mul_(1 - group["a"]).add_(p.grad)

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @overload
    def step(self, closure: None = ..., **kwargs: Any) -> None: ...

    @torch.no_grad()
    def step(
        self,
        closure: Callable[[], float] | None = None,
        **kwargs: Any,
    ) -> float | None:
        """
        Perform a single optimization step.

        Args:
            global_model_params: Global model parameters (model object)
            closure: Optional closure to reevaluate the model

        Returns:
            Optional loss from closure
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        global_model_params = kwargs.get("global_model_params")
        global_references = {}
        if global_model_params is not None:
            local_parameters = [
                parameter
                for group in self.param_groups
                for parameter in group["params"]
            ]
            global_parameters = list(global_model_params.parameters())
            if len(local_parameters) != len(global_parameters):
                raise ValueError("FedMos global/local parameter counts must match")
            for local_parameter, global_parameter in zip(
                local_parameters, global_parameters
            ):
                if local_parameter.shape != global_parameter.shape:
                    raise ValueError("FedMos global/local parameter shapes must match")
                global_references[local_parameter] = global_parameter
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["mu"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                if weight_decay:
                    p.mul_(1 - lr * weight_decay)
                p.add_(self.state[p]["momentum_buffer"], alpha=-lr)
                if global_model_params is not None:
                    reference = global_references[p].to(p.device)
                    p.add_(reference - p, alpha=mu)

        return loss


class FedMosOptimizerStrategy(OptimizerStrategy):
    """Build the client optimizer for FedMosStepStrategy and FedMosUpdateStrategy."""

    def __init__(
        self,
        lr: float = 0.01,
        a: float = 0.9,
        mu: float = 0.9,
        weight_decay: float = 0,
    ):
        """
        Initialize FedMos optimizer strategy.

        Args:
            lr: Learning rate
            a: Local momentum coefficient
            mu: Proximal coefficient
            weight_decay: Weight decay coefficient
        """
        self.lr = lr
        self.a = a
        self.mu = mu
        self.weight_decay = weight_decay

    def create_optimizer(self, model: nn.Module, context: TrainingContext) -> Optimizer:
        """
        Create FedMos optimizer.

        Args:
            model: The model to optimize
            context: Training context

        Returns:
            FedMosOptimizer instance
        """
        return FedMosOptimizer(
            model.parameters(),
            lr=self.lr,
            a=self.a,
            mu=self.mu,
            weight_decay=self.weight_decay,
        )


class FedMosUpdateStrategy(ModelUpdateStrategy):
    """Save the broadcast model for the local proximal pull."""

    def __init__(self):
        """Initialize FedMos update strategy."""
        self.global_model: nn.Module | None = None

    def on_train_start(self, context: TrainingContext) -> None:
        """
        Save global model at start of training.

        Args:
            context: Training context with model
        """
        # Save a copy of the global model
        model = context.model
        if model is None:
            raise ValueError("Training context must provide a model for FedMos.")
        self.global_model = copy.deepcopy(model)
        self.global_model.to(context.device)

        # Store in context for potential use by other strategies
        context.state["fedmos_global_model"] = self.global_model

    def on_train_end(self, context: TrainingContext) -> None:
        """
        Cleanup at end of training.

        Args:
            context: Training context
        """
        # Move global model to CPU to free GPU memory
        global_model = self.global_model
        if global_model is not None:
            global_model.to(torch.device("cpu"))

    def teardown(self, context: TrainingContext) -> None:
        """
        Cleanup resources.

        Args:
            context: Training context
        """
        self.global_model = None


class FedMosOptimizerStrategyFromConfig(FedMosOptimizerStrategy):
    """Read a and mu from algorithm, and lr and weight decay from the optimizer."""

    def __init__(self):
        """Initialize FedMos optimizer strategy from config."""
        config = Config()

        # Read hyperparameters from config with defaults
        a = 0.9
        mu = 0.9
        lr = 0.01
        weight_decay = 0

        if hasattr(config, "algorithm"):
            if hasattr(config.algorithm, "a"):
                a = config.algorithm.a
            if hasattr(config.algorithm, "mu"):
                mu = config.algorithm.mu

        if hasattr(config, "parameters") and hasattr(config.parameters, "optimizer"):
            if hasattr(config.parameters.optimizer, "lr"):
                lr = config.parameters.optimizer.lr
            if hasattr(config.parameters.optimizer, "weight_decay"):
                weight_decay = config.parameters.optimizer.weight_decay
        elif hasattr(config, "trainer") and hasattr(config.trainer, "lr"):
            lr = config.trainer.lr

        super().__init__(lr=lr, a=a, mu=mu, weight_decay=weight_decay)


class FedMosStepStrategy(TrainingStepStrategy):
    """Estimate the local direction with a minibatch first step (Sec. III.C.2)."""

    def __init__(self, create_graph: bool = False, retain_graph: bool = False):
        """Initialize FedMos training step parameters."""
        self.create_graph = create_graph
        self.retain_graph = retain_graph
        self._previous_model: nn.Module | None = None

    def on_train_end(self, context: TrainingContext) -> None:
        """Start the next local run without a previous iterate."""
        self._previous_model = None

    def training_step(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        examples: torch.Tensor,
        labels: torch.Tensor,
        loss_criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        context: TrainingContext,
    ) -> torch.Tensor:
        """Evaluate both iterates on the current batch before updating weights."""
        if not isinstance(optimizer, FedMosOptimizer):
            raise TypeError("FedMosStepStrategy requires a FedMosOptimizer.")
        optimizer.zero_grad()
        loss = loss_criterion(model(examples), labels)
        loss.backward(create_graph=self.create_graph, retain_graph=self.retain_graph)

        # A separate model keeps the second backward pass and any running
        # statistics out of the model being trained.
        previous = self._previous_model
        if previous is None:
            optimizer.update_momentum()
            self._previous_model = copy.deepcopy(model)
        else:
            previous.zero_grad(set_to_none=True)
            loss_criterion(previous(examples), labels).backward()
            optimizer.update_momentum(
                {
                    current: old.grad
                    for current, old in zip(
                        model.parameters(), previous.parameters(), strict=True
                    )
                }
            )
            previous.load_state_dict(model.state_dict())

        optimizer.step(global_model_params=context.state.get("fedmos_global_model"))
        return loss
