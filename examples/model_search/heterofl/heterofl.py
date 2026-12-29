"""
A federated learning training session using HeteroFL

Enmao Diao, Jie Ding, and Vahid Tarokh
“HeteroFL: Computation and Communication Efficient Federated Learning for Heterogeneous Clients,”
in ICLR, 2021.

Reference "https://github.com/dem123456789/HeteroFL-Computation-and-Communication-Efficient-Federated-Learning-for-Heterogeneous-Clients".
"""

import resnet
from heterofl_algorithm import Algorithm
from heterofl_client import HeteroFLLifecycleStrategy as ClientLifecycle
from heterofl_server import Server
from heterofl_trainer import ServerTrainer

from plato.clients import simple
from plato.config import Config


def main() -> None:
    """A Plato federated learning training session using the HeteroFL algorithm."""
    model_name = Config().trainer.model_name
    if model_name == "resnet18":
        model = resnet.resnet18
    else:
        raise ValueError(
            f"No such HeteroFL model: {model_name}. Supported: resnet18."
        )
    server = Server(trainer=ServerTrainer, model=model, algorithm=Algorithm)
    client = simple.Client(model=model, lifecycle_strategy=ClientLifecycle())
    server.run(client)


if __name__ == "__main__":
    main()
