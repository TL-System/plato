"""Human Activity Recognition Using Smartphones, with one input for each sensor.

Source: J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, X. Parra. UCI Machine Learning
Repository, 2013. https://doi.org/10.24432/C54S4K. License: CC BY 4.0.
"""

import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from plato.config import Config
from plato.datasources import base

URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
# The name of each modality and of its files. Both sensors have three axes.
MODALITIES = {"accelerometer": "total_acc", "gyroscope": "body_gyro"}
ACTIVITIES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]


class DataSource(base.DataSource):
    """Windows of 128 readings, as tensors of shape (modality, axis, time)."""

    def __init__(self):
        super().__init__()
        folder = Path(Config().params["data_path"]) / "UCI_HAR"
        archive = folder / "UCI HAR Dataset.zip"
        self.download(URL, str(folder), ready=archive.is_file)

        with zipfile.ZipFile(archive) as files:
            self.trainset = self._load(files, "train")
            self.testset = self._load(files, "test")

    @staticmethod
    def _load(files: zipfile.ZipFile, split: str) -> TensorDataset:
        def read(name: str, columns: int) -> np.ndarray:
            text = files.read(f"UCI HAR Dataset/{split}/{name}_{split}.txt").decode()
            return np.fromstring(text, np.float32, sep=" ").reshape(-1, columns)

        inputs = np.stack(
            [
                np.stack(
                    [read(f"Inertial Signals/{prefix}_{axis}", 128) for axis in "xyz"],
                    axis=1,
                )
                for prefix in MODALITIES.values()
            ],
            axis=1,
        )
        labels = read("y", 1)[:, 0].astype(np.int64) - 1
        return TensorDataset(torch.from_numpy(inputs), torch.from_numpy(labels))

    def targets(self):
        """Return the activity of each training window."""
        return self.require_trainset().tensors[1].numpy()

    def classes(self):
        """Return the names of the activities."""
        return ACTIVITIES
