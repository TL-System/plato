"""Files that example clients keep belong to one client and one run."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from plato.config import Config
from tests.integration.utils import build_minimal_config, configure_environment

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def hermes_client(client_id):
    trainer_module = importlib.import_module("hermes_trainer")
    trainer = trainer_module.Trainer(model=lambda: torch.nn.Linear(2, 2))
    trainer.set_client_id(client_id)

    def save():
        trainer.current_round = 1
        trainer._set_run_context()
        trainer.context.state["hermes_mask"] = [np.array([[1.0, 1.0], [0.0, 0.0]])]
        trainer._accept_result()

    def load_in_training():
        trainer.current_round = 2
        trainer._set_run_context()
        trainer._load_private_state()
        mask = trainer.context.state["hermes_mask"]
        if mask is None:
            return False
        model = trainer_module.pruning.apply_mask(
            torch.nn.Linear(2, 2), list(mask), trainer.device
        )
        return model.weight_mask.tolist()

    def load_in_client():
        processor = importlib.import_module("hermes_processor").SendMaskProcessor(
            client_id, trainer.context.state["hermes_mask"]
        )
        mask = processor.process({})[1]
        return mask is not None and mask[0].tolist()

    return save, load_in_training, load_in_client


def fedscr_client(client_id):
    trainer = importlib.import_module("fedscr_trainer").Trainer(
        model=lambda: torch.nn.Conv2d(1, 1, 1)
    )
    trainer.set_client_id(client_id)

    def save():
        trainer.current_round = 1
        trainer._set_run_context()
        trainer.context.state["residuals"] = {"weight": np.array([0.25])}
        trainer._accept_result()

    def load():
        trainer.current_round = 2
        trainer._set_run_context()
        trainer._load_private_state()
        residuals = trainer.context.state["residuals"]
        return residuals.get("weight", np.array([0])).tolist()

    return save, load, load


def maskcrypt_client(client_id):
    checkpoints = Path(Config().params["checkpoint_path"])
    checkpoints.mkdir(parents=True, exist_ok=True)
    processor = importlib.import_module("maskcrypt_callbacks").ModelEstimateProcessor(
        client_id
    )
    strategy = importlib.import_module("maskcrypt_client").MaskCryptTrainingStrategy(
        encrypt_ratio=0.5,
        random_mask=False,
        checkpoint_path=str(checkpoints),
        attack_prep_dir=f"{Config().data.datasource}_toy_0.5",
    )
    utils = importlib.import_module("maskcrypt_utils")

    def save():
        processor.process(
            {
                "unencrypted_weights": np.array([1.0, 2.0]),
                "encrypted_weights": None,
                "indices": [],
            }
        )

    def load():
        estimate = utils.get_est(strategy._get_estimate_path(client_id))
        return estimate is not None and estimate.tolist()

    return save, None, load


@pytest.mark.parametrize(
    ("folder", "client", "kept", "initial"),
    [
        ("personalized_fl/hermes", hermes_client, [[1, 1], [0, 0]], False),
        ("model_pruning/fedscr", fedscr_client, [0.25], [0]),
        ("secure_aggregation/maskcrypt", maskcrypt_client, [1, 2], False),
    ],
    ids=["hermes", "fedscr", "maskcrypt"],
)
def test_only_the_same_run_reads_a_clients_file(
    tmp_path, monkeypatch, folder, client, kept, initial
):
    monkeypatch.syspath_prepend(str(EXAMPLES / folder))
    config = build_minimal_config(model_name="toy")
    config["clients"].update(
        pruning_target=0.5, pruning_amount=0.2, encrypt_ratio=0.5, random_mask=False
    )

    def read(session, client_id, save_first=False):
        with configure_environment(config, runtime_root=tmp_path) as run:
            run.params["session_id"] = session
            save, load_in_training, load_in_client = client(client_id)
            if save_first:
                save()
            trained = load_in_training() if load_in_training else None
            result = load_in_client()
            assert trained is None or trained == result
            return result

    assert read("first", 1, save_first=True) == kept
    assert read("first", 1) == kept
    assert read("first", 2) == initial
    assert read("second", 1) == initial


def test_fedscr_server_leaves_accepted_client_versions_intact(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "model_pruning/fedscr"))
    server = importlib.import_module("fedscr_server").Server
    with configure_environment(build_minimal_config(), runtime_root=tmp_path) as run:
        for session in ("first", "second"):
            run.params["session_id"] = session
            save, _, load = fedscr_client(1)
            save()
        server.server_will_close(SimpleNamespace(total_clients=1))
        assert load() == [0.25]
        run.params["session_id"] = "first"
        assert fedscr_client(1)[2]() == [0.25]
