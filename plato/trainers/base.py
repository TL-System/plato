"""
Base class for trainers.
"""

import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any, Never

from plato.config import Config
from plato.utils.checkpoint_paths import checkpoint_name, checkpoint_path

if TYPE_CHECKING:
    from plato.trainers.mlx import MLXTrainingContext
    from plato.trainers.strategies.base import TrainingContext

_PRIVACY_STOP = "PLATO_PRIVACY_STOP_FILE"


@contextmanager
def report_privacy_stop() -> Generator[None]:
    """Keep the first budget error through worker exits and socket disconnects."""
    if _PRIVACY_STOP in os.environ:
        # The outer launcher owns the file, including across spawned processes.
        yield
        return

    with NamedTemporaryFile("r", encoding="utf-8", delete_on_close=False) as errors:
        os.environ[_PRIVACY_STOP] = errors.name
        try:
            yield
        finally:
            del os.environ[_PRIVACY_STOP]
            if message := errors.readline().strip():
                sys.stdout.flush()
                raise ValueError(message) from None


def stop_for_privacy_budget(message: str) -> Never:
    """Pass only the log message to the local launcher."""
    if path := os.environ.get(_PRIVACY_STOP):
        with open(path, "a", encoding="utf-8") as errors:
            errors.write(message + "\n")
    raise ValueError(message)


def check_private_training(
    trainer: Any, *, personalization: bool = False, loss_report: str | None = None
) -> None:
    """Check the trainer a factory actually returned against the requested run."""
    settings = Config().trainer
    if settings.get("type") == "diff_privacy":
        requested = 'trainer.type = "diff_privacy"'
    else:
        requested = next(
            (f"trainer.{key}" for key in settings if key.startswith("dp_")), None
        )
    private = getattr(trainer, "is_private", False)
    if loss_report and (private or requested):
        raise ValueError(
            f"{loss_report} cannot use private training because its score "
            "reveals training loss outside the privacy budget."
        )
    if personalization and (private or requested):
        raise ValueError(
            "fedavg_personalized cannot use private training. The privacy budget "
            "does not cover the extra personalization round."
        )
    if requested and not private:
        cls = type(trainer)
        raise ValueError(
            f"{requested} requires a private trainer, but the client built "
            f"{cls.__module__}.{cls.__qualname__}."
        )


def reports_train_loss(trainer: Any) -> bool:
    """Use the same rule for client reports and shared progress logs."""
    return not getattr(trainer, "is_private", False) and getattr(
        trainer, "report_train_loss", True
    )


def simulated_training_time(client_id: int, epochs: int) -> float | None:
    """Return when a client finishes an epoch by `clients.sleep_simulation`.

    The reports and the saved epochs of a client both use this clock. It is None
    without the simulation. Then both use the measured time since `train` began.
    """
    clients = Config().clients
    if not getattr(clients, "sleep_simulation", False):
        return None
    sleep_times = Config().client_sleep_times
    if sleep_times is None:
        sleep_times = Config().simulate_client_speed()
    delay = float(sleep_times[max(client_id - 1, 0)])
    return (clients.avg_training_time + delay) * epochs


class Trainer(ABC):
    """Base class for all the trainers."""

    is_private = False
    # Trainers with their own loop, a second optimizer or a second phase opt out.
    supports_local_steps = False

    if TYPE_CHECKING:
        # Each backend creates its own context. The base never replaces it.
        @property
        def context(self) -> TrainingContext | MLXTrainingContext: ...

    def __init__(self):
        self._check_local_steps()
        self.device = Config().device()
        self.client_id = 0
        self.current_round = 0
        # Set at the clients of an edge server, where current_round starts over.
        self.current_global_round = 0

    @property
    def model(self) -> Any | None:
        """The trainer and its strategies share one model slot."""
        return self.context.model

    @model.setter
    def model(self, model: Any | None) -> None:
        self.context.model = model

    def _check_local_steps(self) -> None:
        """Reject local-step settings that this session would not follow."""
        config = Config().trainer
        steps = getattr(config, "local_steps_per_round", None)
        if steps is not None and (type(steps) is not int or steps < 1):
            raise ValueError(
                "trainer.local_steps_per_round must be a positive integer, "
                f"got {steps!r}."
            )
        if steps is None and not getattr(config, "preserve_optimizer_state", False):
            return
        server_type = getattr(Config().server, "type", None) or Config().algorithm.type
        unsupported = None
        if server_type not in ("fedavg", "fedavg_lora", "diloco"):
            unsupported = f"The server type {server_type}"
        elif not self.supports_local_steps:
            unsupported = f"{type(self).__module__}.{type(self).__name__}"
        if unsupported:
            raise ValueError(
                f"{unsupported} does not support trainer.local_steps_per_round or "
                "trainer.preserve_optimizer_state."
            )
        if steps and getattr(Config().clients, "sleep_simulation", False):
            raise ValueError(
                "clients.sleep_simulation does not support "
                "trainer.local_steps_per_round. It computes training times from epochs."
            )

    def set_client_id(self, client_id):
        """Setting the client ID."""
        self.client_id = client_id

    def set_test_data(self, testset: Any, sampler: Any) -> None:
        """Take the client's own test data, for a test during its training."""

    def partition(self, sampler: Any) -> Any:
        """Return the sampler to train with. The client reports its number of rows."""
        return sampler

    def require_model(self) -> Any:
        """Return the model instance, ensuring it is available."""
        if self.model is None:
            raise RuntimeError("Trainer model has not been initialised.")

        return self.model

    @abstractmethod
    def save_model(self, filename=None, location=None):
        """Saving the model to a file."""
        raise TypeError("save_model() not implemented.")

    @abstractmethod
    def load_model(self, filename=None, location=None):
        """Loading pre-trained model weights from a file."""
        raise TypeError("load_model() not implemented.")

    @staticmethod
    def save_accuracy(accuracy, filename=None):
        """Saving the test accuracy to a file."""
        model_path = Config().params["model_path"]
        model_name = Config().trainer.model_name

        if not os.path.exists(model_path):
            os.makedirs(model_path)

        accuracy_path = checkpoint_path(
            model_path, filename if filename is not None
            else checkpoint_name(model_name, suffix=".acc"),
        )

        os.makedirs(os.path.dirname(accuracy_path), exist_ok=True)
        with open(accuracy_path, "w", encoding="utf-8") as file:
            file.write(str(accuracy))

    @staticmethod
    def load_accuracy(filename=None):
        """Loading the test accuracy from a file."""
        model_path = Config().params["model_path"]
        model_name = Config().trainer.model_name

        accuracy_path = checkpoint_path(
            model_path, filename if filename is not None
            else checkpoint_name(model_name, suffix=".acc"),
        )

        with open(accuracy_path, encoding="utf-8") as file:
            accuracy = float(file.read())

        return accuracy

    def pause_training(self):
        """Remove files of running trainers."""
        if hasattr(Config().trainer, "max_concurrency"):
            model_name = Config().trainer.model_name
            model_path = Config().params["model_path"]
            components = (model_name, self.client_id, Config().params["run_id"])
            primary = checkpoint_name(*components, suffix=".safetensors")
            filenames = [primary, primary + ".pkl", primary + ".hf"]
            filenames.extend(
                checkpoint_name(*components, suffix=suffix)
                for suffix in (".acc", ".eval.pkl", ".train.pkl")
            )
            for filename in filenames:
                path = checkpoint_path(model_path, filename)
                if os.path.exists(path):
                    os.remove(path)

    @abstractmethod
    def train(self, trainset, sampler, **kwargs) -> float:
        """The main training loop in a federated learning workload.

        Arguments:
        trainset: The training dataset.
        sampler: the sampler that extracts a partition for this client.

        Returns:
        float: The training time.
        """

    @abstractmethod
    def test(self, testset, sampler=None, **kwargs) -> float:
        """Testing the model using the provided test dataset.

        Arguments:
        testset: The test dataset.
        sampler: The sampler that extracts a partition of the test dataset.
        """
