"""Server trainer for AnyCostFL."""

from plato.config import Config
from plato.trainers.basic import Trainer


class ServerTrainer(Trainer):
    """Build the server model with the configured parameters."""

    def __init__(self, model=None, callbacks=None):
        super().__init__(model=model, callbacks=callbacks)
        if model is not None:
            self.model = model(**Config().parameters.model._asdict())
