"""
A federated learning training session using FedRolexFL

Alam, Samiul and Liu, Luyang and Yan, Ming and Zhang, Mi
“FedRolex: Model-Heterogeneous Federated Learning with Rolling Sub-Model Extraction,”
in FedRolex NIPS2022.

"""

from fedrolex_algorithm import Algorithm
from fedrolex_client import FedRolexLifecycleStrategy as ClientLifecycle
from fedrolex_server import Server
from fedrolex_trainer import ServerTrainer
from resnet import resnet18

from plato.clients import simple
from plato.config import Config


def main() -> None:
    """A Plato federated learning training session using the FedRolexFL algorithm."""
    model_name = Config().trainer.model_name
    if model_name == "resnet18":
        model = resnet18
    else:
        raise ValueError(
            f"No such FedRolex model: {model_name}. Supported: resnet18."
        )
    server = Server(model=model, algorithm=Algorithm, trainer=ServerTrainer)
    client = simple.Client(model=model, lifecycle_strategy=ClientLifecycle())
    server.run(client)


if __name__ == "__main__":
    main()
