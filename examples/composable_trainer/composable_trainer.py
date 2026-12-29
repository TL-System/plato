r"""Run five local training examples on synthetic data, without a server.

    uv run --locked python examples/composable_trainer/composable_trainer.py \
        -c configs/MNIST/fedavg_lenet5.toml --cpu
"""

import torch
from torch import nn, optim
from torch.utils.data import TensorDataset

from plato.config import Config
from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies import (
    AdamOptimizerStrategy,
    CompositeLossStrategy,
    CosineAnnealingLRSchedulerStrategy,
    CrossEntropyLossStrategy,
    DefaultDataLoaderStrategy,
    DefaultLossCriterionStrategy,
    DefaultLRSchedulerStrategy,
    DefaultOptimizerStrategy,
    GradientAccumulationStepStrategy,
    L2RegularizationStrategy,
    MixedPrecisionStepStrategy,
)


def make_optimizer(model: nn.Module) -> optim.AdamW:
    """Bind the optimizer to the model that is about to train."""
    return optim.AdamW(model.parameters(), lr=0.01)


def make_schedule(optimizer: optim.Optimizer) -> optim.lr_scheduler.StepLR:
    """Halve the rate after each epoch."""
    return optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)


class SmallBatches(DefaultDataLoaderStrategy):
    """Cap the batch size on CPU while keeping the client's sampler."""

    def create_train_loader(self, trainset, sampler, batch_size, context):
        if context.device.type == "cpu":
            batch_size = min(batch_size, 8)
        return super().create_train_loader(trainset, sampler, batch_size, context)


def train(name: str, trainer: ComposableTrainer, data: TensorDataset) -> None:
    """Train for one round and print the mean loss of each epoch."""
    config = {"epochs": 3, "batch_size": 16, "run_id": name}
    trainer.train_model(config, data, range(len(data)))
    losses = trainer.run_history.get_metric_values("train_loss")
    print(name, " ".join(f"{loss:.4f}" for loss in losses))


def main() -> None:
    """Use the same inputs for a regression and a classification task."""
    torch.manual_seed(17)
    inputs = torch.randn(256, 10)
    scores = inputs @ torch.randn(10, 1)
    regression = TensorDataset(inputs, scores)
    classification = TensorDataset(inputs, (scores[:, 0] > 0).long())

    # The default trainer reads the optimizer and loss from the configuration.
    train("Defaults", ComposableTrainer(model=nn.Linear(10, 2)), classification)

    trainer = ComposableTrainer(
        model=nn.Linear(10, 1),
        loss_strategy=DefaultLossCriterionStrategy(nn.MSELoss()),
        optimizer_strategy=DefaultOptimizerStrategy(make_optimizer),
        lr_scheduler_strategy=DefaultLRSchedulerStrategy(make_schedule),
    )
    train("PyTorch loss, optimizer and schedule", trainer, regression)

    trainer = ComposableTrainer(
        model=nn.Linear(10, 2),
        loss_strategy=CrossEntropyLossStrategy(label_smoothing=0.05),
        optimizer_strategy=AdamOptimizerStrategy(lr=0.001),
        training_step_strategy=GradientAccumulationStepStrategy(accumulation_steps=4),
        lr_scheduler_strategy=CosineAnnealingLRSchedulerStrategy(T_max=3),
    )
    train("Gradient accumulation and cosine decay", trainer, classification)

    trainer = ComposableTrainer(
        model=nn.Linear(10, 2),
        loss_strategy=CompositeLossStrategy(
            [CrossEntropyLossStrategy(), L2RegularizationStrategy(weight=0.001)]
        ),
        data_loader_strategy=SmallBatches(),
    )
    train("Regularization and a custom loader", trainer, classification)

    use_amp = Config().device().startswith("cuda")
    trainer = ComposableTrainer(
        model=nn.Linear(10, 2),
        training_step_strategy=MixedPrecisionStepStrategy(enabled=use_amp),
    )
    train(f"Mixed precision ({'on' if use_amp else 'off'})", trainer, classification)


if __name__ == "__main__":
    main()
