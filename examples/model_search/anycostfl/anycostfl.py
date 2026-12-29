"""
A federated learning training session using AnyCostFL

Peichun Li, Guoliang Cheng, Xumin Huang, Jiawen Kang, Rong Yu, Yuan Wu, Miao Pan
“AnycostFL: Efficient On-Demand Federated Learning over Heterogeneous Edge Device,”
in InfoCom 2023.

"""

from anycostfl_algorithm import Algorithm
from anycostfl_client import AnyCostFLLifecycleStrategy as ClientLifecycle
from anycostfl_server import Server
from anycostfl_trainer import ServerTrainer
from resnet import resnet18

from plato.clients import simple
from plato.config import Config


def main() -> None:
    """A Plato federated learning training session using the AnyCostFL algorithm."""
    model_name = Config().trainer.model_name
    if model_name == "resnet18":
        model = resnet18
    else:
        raise ValueError(
            f"No such AnyCostFL model: {model_name}. Supported: resnet18."
        )
    server = Server(model=model, algorithm=Algorithm, trainer=ServerTrainer)
    client = simple.Client(model=model, lifecycle_strategy=ClientLifecycle())
    server.run(client)


if __name__ == "__main__":
    main()
