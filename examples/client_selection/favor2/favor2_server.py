"""FedAvg with a first contact before round one and a fixed Favor 2 agent."""

import logging
from pathlib import Path

import torch
from favor2_agent import Agent
from favor2_client import check_privacy, linear_layer
from favor2_selection_strategy import Favor2SelectionStrategy
from safetensors import SafetensorError, safe_open

from plato.clients.transport import TransportLimits
from plato.config import Config
from plato.servers import fedavg


def check_config() -> None:
    """Reject unsupported runs before Plato constructs or starts its workers."""
    config = Config()
    check_privacy()
    clients, server, algorithm = config.clients, config.server, config.algorithm
    if (
        server.get("type") == "fedavg_he"
        or clients.get("type") == "simple_he"
        or clients.get("encrypt_ratio")
        or set(clients.get("outbound_processors", []))
        - {"safetensor_encode", "model_compress"}
        or set(server.get("inbound_processors", []))
        - {"safetensor_decode", "model_decompress"}
    ):
        raise ValueError(
            "Favor 2 needs unmodified layer uploads. Only safetensors and "
            "lossless compression are supported."
        )
    if not server.get("synchronous", True) or any(
        server.get(key) for key in ("asynchronous", "fedbuff", "request_update")
    ):
        raise ValueError("Favor 2 requires synchronous rounds.")
    if (
        algorithm.get("cross_silo")
        or "total_silos" in algorithm
        or server.get("type") == "fedavg_cross_silo"
    ):
        raise ValueError("Favor 2 does not support cross-silo training.")
    if server.get("disable_clients"):
        raise ValueError("Favor 2 requires Plato to start clients itself.")
    if config.args.resume:
        raise ValueError("Favor 2 needs a fresh first contact. Remove --resume.")
    batches = server.get("favor2", {}).get("contact_batches", 10)
    if type(batches) is not int or batches < 1:
        raise ValueError("server.favor2.contact_batches must be a positive integer.")


def load_agent() -> Agent:
    """Read a matching agent on the CPU before the first contact."""
    config = Config()
    dataset = config.data.dataset_name
    path = config.server.get("favor2", {}).get("agent_path")
    if path:
        path = Path(config.params["base_path"]) / path
    else:
        path = Path(__file__).with_name(f"{dataset.lower()}-agent.safetensors")
    expected = {
        "algorithm": "mc",
        "dataset": dataset,
        "model": config.trainer.model_name,
    }
    try:
        with safe_open(path, framework="pt", device="cpu") as file:
            metadata = file.metadata() or {}
            for key, value in expected.items():
                if metadata.get(key) != value:
                    raise ValueError(f"expected {key}={value!r}")
            weights = {key: file.get_tensor(key) for key in file.keys()}
        agent = Agent()
        agent.load_state_dict(weights)
        if not all(torch.isfinite(p).all() for p in agent.parameters()):
            raise ValueError("non-finite weights")
    except (OSError, SafetensorError, RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot load Favor 2 agent {path}: {error}") from error
    return agent.eval()


class Server(fedavg.Server):
    """Reuse local workers for all contacts and skip aggregation in round zero."""

    client_selection_strategy: Favor2SelectionStrategy

    def __init__(self, model=None, datasource=None, trainer=None) -> None:
        check_config()
        super().__init__(model=model, datasource=datasource, trainer=trainer)

    def init_trainer(self) -> None:
        super().init_trainer()
        trainer = self.require_trainer()
        check_privacy(trainer)
        name = Config().server.get("favor2", {}).get("layer")
        layer = linear_layer(trainer.require_model(), name)
        self.client_selection_strategy = Favor2SelectionStrategy(
            load_agent(), layer, self.total_clients
        )

    def _set_round_size(self, count: int) -> None:
        self.uplink_bandwidth *= self.clients_per_round / count
        self.clients_per_round = self.context.clients_per_round = count
        self.transport_limits = TransportLimits.from_config(count)

    def training_will_start(self) -> None:
        super().training_will_start()
        # Plato increments the number before selecting and dispatching a round.
        self.current_round = -1
        self._set_round_size(self.total_clients)
        logging.info("[Favor 2] Contacting all %d clients.", self.total_clients)

    @property
    def _batched(self) -> bool:
        return super()._batched or self.current_round == 0

    async def _process_reports(self) -> None:
        if self.current_round == 0:
            self.client_selection_strategy.initialize(self.updates)
            self._set_round_size(Config().clients.per_round)
        else:
            await super()._process_reports()

    async def wrap_up(self) -> None:
        if self.current_round > 0:
            await super().wrap_up()
