"""
A federated learning server using Port.

Reference:

"How Asynchronous can Federated Learning Be?"

"""

import os

os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import port_server


def main():
    """Run Port with the configured clients."""
    server = port_server.Server()
    try:
        server.run()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
