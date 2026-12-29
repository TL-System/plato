"""Real image metrics for the optional gradient-leakage-attacks workspace."""

import importlib
from pathlib import Path

import pytest
import torch

from plato.config import TomlConfigLoader
from plato.servers import fedavg
from tests.integration.utils import configure_environment


@pytest.mark.filterwarnings("error:size_average and reduce args:UserWarning")
def test_pretrained_vgg_distance_and_ssim(monkeypatch):
    example = Path(__file__).resolve().parents[2] / "examples/gradient_leakage_attacks"
    config = TomlConfigLoader(example / "untrained_eval_delta.toml").load()
    monkeypatch.syspath_prepend(str(example))
    with configure_environment(config), torch.no_grad():
        server = importlib.import_module("dlg_server")
        assert server.cross_entropy.reduction == "mean"
        # So that the attack can resume a checkpoint of `fedavg_pretraining.py`.
        assert server.Server.save_extra is fedavg.Server.save_extra
        metrics = importlib.import_module("utils.evaluations")
        image = torch.linspace(-1, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
        distance = metrics.LOSS_FN
        assert distance(image, image).item() == pytest.approx(0.0)
        # LPIPS 0.1.4 with its original VGG calibration on PyTorch 2.14.1.
        assert distance(image, -image).item() == pytest.approx(1.174253, rel=1e-4)
        assert metrics.compute_ssim_library(image, image) == pytest.approx(1.0)
