"""Target network updates shared by the BYOL and FedEMA examples."""

from lightly.models.utils import update_momentum
from lightly.utils.scheduler import cosine_schedule

from plato.callbacks.trainer import TrainerCallback


class BYOLMomentumCallback(TrainerCallback):
    """Update the target encoder and projector after each online optimizer step."""

    def on_train_step_end(self, trainer, config, batch, loss, **kwargs) -> None:
        if trainer.current_round > config["rounds"]:
            return

        batches = len(trainer.train_loader)
        steps_per_round = config["epochs"] * batches
        step = (trainer.current_round - 1) * steps_per_round
        step += (trainer.current_epoch - 1) * batches + batch
        total_steps = config["rounds"] * steps_per_round
        # BYOL §3.3 divides by the total steps. Lightly divides by max_steps - 1.
        momentum = cosine_schedule(step, total_steps + 1, 0.996, 1.0)
        model = trainer.model
        update_momentum(model.encoder, model.momentum_encoder, m=momentum)
        update_momentum(model.projector, model.momentum_projector, m=momentum)
