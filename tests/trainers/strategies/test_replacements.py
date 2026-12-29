"""Two epochs of a small classifier with each replacement strategy."""

import pytest
import torch
from torch import nn, optim
from torch.optim import lr_scheduler as lr
from torch.utils.data import TensorDataset

from plato.trainers.composable import ComposableTrainer
from plato.trainers.strategies import (
    DefaultDataLoaderStrategy,
    DefaultLossCriterionStrategy,
    DefaultLRSchedulerStrategy,
    DefaultOptimizerStrategy,
)


class SmallBatches(DefaultDataLoaderStrategy):
    """Limit the configured batch size on a client with little memory."""

    def create_train_loader(self, trainset, sampler, batch_size, context):
        return super().create_train_loader(
            trainset, sampler, min(batch_size, 1), context
        )


# Each row records both epoch losses, both final weights and the final rate.
@pytest.mark.parametrize(
    "slot, strategy, expected",
    [
        (
            "optimizer",
            DefaultOptimizerStrategy(
                lambda m: optim.SGD(m.parameters(), lr=0.05, momentum=0.8)
            ),
            (0.758255839, 0.742479980, -0.448851258, 0.198851272, 0.05),
        ),
        (
            "optimizer",
            DefaultOptimizerStrategy(
                lambda m: optim.AdamW(m.parameters(), lr=0.025, weight_decay=0.1)
            ),
            (0.765614510, 0.751757026, -0.494500518, 0.246991187, 0.025),
        ),
        (
            "optimizer",
            DefaultOptimizerStrategy(
                lambda m: optim.RMSprop(m.parameters(), lr=0.02, alpha=0.9)
            ),
            (0.792691469, 0.765612483, -0.482030660, 0.232030720, 0.02),
        ),
        (
            "lr_scheduler",
            DefaultLRSchedulerStrategy(lambda o: lr.StepLR(o, step_size=1, gamma=0.5)),
            (0.767078400, 0.742718935, -0.440436363, 0.190436408, 0.025),
        ),
        (
            "lr_scheduler",
            DefaultLRSchedulerStrategy(lambda o: lr.MultiStepLR(o, [1], gamma=0.2)),
            (0.767078400, 0.737539172, -0.451374829, 0.201374859, 0.02),
        ),
        (
            "lr_scheduler",
            DefaultLRSchedulerStrategy(lambda o: lr.ExponentialLR(o, gamma=0.75)),
            (0.767078400, 0.747079909, -0.431000471, 0.181000501, 0.05625),
        ),
        (
            "lr_scheduler",
            DefaultLRSchedulerStrategy(
                lambda o: lr.CosineAnnealingWarmRestarts(o, T_0=2)
            ),
            (0.767078400, 0.742718935, -0.440436363, 0.190436408, 0.1),
        ),
        (
            "lr_scheduler",
            DefaultLRSchedulerStrategy(
                lambda o: lr.LinearLR(o, start_factor=0.2, total_iters=2)
            ),
            (0.753027558, 0.756878972, -0.468072772, 0.218072832, 0.1),
        ),
        (
            "lr_scheduler",
            DefaultLRSchedulerStrategy(
                lambda o: lr.PolynomialLR(o, total_iters=2, power=2)
            ),
            (0.767078400, 0.738398373, -0.449581295, 0.199581325, 0.0),
        ),
        (
            "loss",
            DefaultLossCriterionStrategy(nn.MSELoss()),
            (0.797344923, 0.621303201, -0.140747085, 0.240686044, 0.1),
        ),
        (
            "loss",
            DefaultLossCriterionStrategy(
                nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0, 1.0]))
            ),
            (0.932440400, 0.924613416, -0.421520859, 0.242405966, 0.1),
        ),
        (
            "loss",
            DefaultLossCriterionStrategy(nn.NLLLoss(weight=torch.tensor([1.0, 2.0]))),
            (0.659616709, 0.658648074, -0.479958802, 0.229958802, 0.1),
        ),
        pytest.param(
            "data_loader",
            DefaultDataLoaderStrategy(
                num_workers=1, prefetch_factor=3, persistent_workers=True
            ),
            (0.767078400, 0.751480699, -0.421279490, 0.171279520, 0.1),
            marks=pytest.mark.slow,
        ),
        (
            "data_loader",
            SmallBatches(),
            (0.807114363, 0.776309729, -0.336779714, 0.086779714, 0.1),
        ),
        (
            "data_loader",
            DefaultDataLoaderStrategy(shuffle=True),
            (0.773666918, 0.753602624, -0.430108428, 0.180108428, 0.1),
        ),
    ],
)
def test_two_epoch_replacement(temp_config, slot, strategy, expected):
    torch.manual_seed(17)
    inputs = torch.tensor([[-1.0], [0.5], [1.0], [2.0]])
    labels = torch.tensor([0, 1, 1, 0])
    linear = nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[-0.5], [0.25]]))
    model = linear
    if slot == "loss":
        if isinstance(strategy.loss_fn, nn.NLLLoss):
            model = nn.Sequential(linear, nn.LogSoftmax(dim=1))
        else:
            labels = nn.functional.one_hot(labels).float()

    trainer = ComposableTrainer(model=model, **{f"{slot}_strategy": strategy})
    trainer.train_model(
        {"epochs": 2, "batch_size": 2, "run_id": "test"},
        TensorDataset(inputs, labels),
        None,
    )
    losses = trainer.run_history.get_metric_values("train_loss")
    weights = linear.weight.detach().flatten().tolist()
    assert trainer.optimizer is not None
    rate = trainer.optimizer.param_groups[0]["lr"]
    assert (*losses, *weights, rate) == pytest.approx(expected, abs=1e-7)
