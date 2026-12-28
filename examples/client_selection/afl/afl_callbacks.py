"""Trainer callbacks for Active Federated Learning."""

import torch

from plato.callbacks.trainer import TrainerCallback


class AFLPreTrainingLossCallback(TrainerCallback):
    """Capture the client's loss before any local updates for valuation."""

    def on_train_epoch_start(self, trainer, config, **kwargs) -> None:
        """Sum per-example losses on the incoming global model."""
        if trainer.current_epoch != 1:
            return

        model = trainer.model
        was_training = model.training
        model.eval()
        total_loss = 0.0
        try:
            with torch.no_grad():
                for examples, labels in trainer.train_loader:
                    outputs = model(examples.to(trainer.device))
                    loss = trainer.loss_strategy.compute_loss(
                        outputs, labels.to(trainer.device), trainer.context
                    )
                    # The default criterion averages each batch, including the last.
                    total_loss += loss.item() * labels.size(0)
        finally:
            model.train(was_training)

        trainer.run_history.update_metric("pre_train_loss", total_loss)
