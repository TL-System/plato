"""
A federated learning training session using FedAsync with strategy pattern.

Reference:

Xie, C., Koyejo, S., Gupta, I. "Asynchronous federated optimization,"
in Proc. 12th Annual Workshop on Optimization for Machine Learning (OPT 2020).

https://opt-ml.org/papers/2020/paper_28.pdf
"""

import fedasync_server_strategy

from plato.clients import simple


def main():
    """A Plato federated learning training session using FedAsync strategy."""
    server = fedasync_server_strategy.Server()
    server.run(simple.Client())


if __name__ == "__main__":
    main()
