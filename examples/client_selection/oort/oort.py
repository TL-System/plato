"""
A federated learning training session using Oort with strategy pattern.

Reference:

F. Lai, X. Zhu, H. V. Madhyastha and M. Chowdhury, "Oort: Efficient Federated Learning via
Guided Participant Selection," in USENIX Symposium on Operating Systems Design and Implementation
(OSDI 2021), July 2021.
"""

import oort_server
import oort_trainer
from oort_client import OortReportingStrategy

from plato.clients import simple


def main():
    """A Plato federated learning training session using Oort strategy."""
    trainer = oort_trainer.Trainer
    client = simple.Client(trainer=trainer, reporting_strategy=OortReportingStrategy())
    server = oort_server.Server(trainer=trainer)
    server.run(client)


if __name__ == "__main__":
    main()
