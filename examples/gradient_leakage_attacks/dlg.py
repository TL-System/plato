"""
A federated learning training session with the honest-but-curious server.
The server can analyze periodic gradients from certain clients to
perform the gradient leakage attacks and reconstruct the training data of the victim clients.
"""

import dlg_model
import dlg_server
import dlg_trainer
from dlg_client import DLGTrainingStrategy

from plato.clients import simple


def main():
    """A Plato federated learning training session with the honest-but-curious server."""
    model = dlg_model.get()
    trainer = dlg_trainer.Trainer
    client = simple.Client(
        model=model, trainer=trainer, training_strategy=DLGTrainingStrategy()
    )
    server = dlg_server.Server(model=model, trainer=trainer)
    server.run(client)


if __name__ == "__main__":
    main()
