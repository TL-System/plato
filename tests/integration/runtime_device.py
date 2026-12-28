"""Run a separately started CPU device on its own tiny local dataset."""

import time
from pathlib import Path

import socketio
import torch
from torch.utils.data import TensorDataset

from plato.client import run
from plato.clients import simple
from plato.config import Config
from plato.datasources.base import DataSource
from plato.servers import fedavg
from plato.trainers.composable import ComposableTrainer


class LocalData(DataSource):
    def __init__(self):
        super().__init__()
        n = Config().args.id or 2
        self.trainset = TensorDataset(torch.ones(n, 1, 28, 28), torch.arange(n))
        self.testset = self.trainset


class DeviceTrainer(ComposableTrainer):
    def test(self, testset, sampler=None, **kwargs) -> float:
        time.sleep(5)
        return super().test(testset, sampler, **kwargs)

    def train(self, trainset, sampler, **kwargs) -> float:
        print(f"training {self.client_id} {self.current_round} {len(trainset)}")
        gate = Path(f"pause-{self.client_id}-{self.current_round}")
        deadline = time.monotonic() + 30
        while gate.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        return super().train(trainset, sampler, **kwargs)


class ObserveRounds(fedavg.Server):
    def weights_aggregated(self, updates):
        reports = sorted((u.client_id, u.report.num_samples) for u in updates)
        print(f"round {self.current_round} received {reports}")


if __name__ == "__main__":
    torch.manual_seed(1)
    if Config().args.id is None:
        server = ObserveRounds(datasource=LocalData, trainer=DeviceTrainer)
        # Exercise the real default on a shorter clock (20 s -> 2 s, 150 s -> 15 s).
        server.ping_timeout /= 10
        server.run()
    else:
        # Devices in separate containers can both be PID 1.
        emit = socketio.AsyncClient.emit

        async def same_pid(self, event, data=None, namespace=None, callback=None):
            if event == "client_alive" and isinstance(data, dict):
                data["pid"] = 1
            await emit(self, event, data, namespace=namespace, callback=callback)

        socketio.AsyncClient.emit = same_pid
        run(
            Config().args.id,
            None,
            client=simple.Client(datasource=LocalData, trainer=DeviceTrainer),
        )
