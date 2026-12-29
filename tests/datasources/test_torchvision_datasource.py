"""Tests for the generic torchvision datasource."""

from __future__ import annotations

import runpy
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from torchvision import transforms as tv_transforms

from plato.config import Config as BaseConfig
from plato.datasources import torchvision as torchvision_ds


class _StubTransforms:
    """Minimal replacement for torchvision.transforms."""

    def ToTensor(self):
        return "to_tensor"


class _DummyCelebA:
    """Stand-in for torchvision.datasets.CelebA capturing constructor arguments."""

    def __init__(
        self,
        root,
        split="train",
        target_type=None,
        transform=None,
        target_transform=None,
        download=True,
        **unused_kwargs,
    ):
        del unused_kwargs
        self.root = root
        self.split = split
        self.target_type = target_type
        self.transform = transform
        self.target_transform = target_transform
        self.download = download
        # Simulate identity labels for three samples.
        self.identity = torch.arange(3).reshape(-1, 1)
        self.data = list(range(3))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        attr = torch.zeros(1)
        identity = torch.tensor([index])
        label = (attr, identity)
        if self.target_transform is not None:
            label = self.target_transform(label)
        return self.data[index], label


class _SlowDownload:
    """A dataset whose download takes a while to write its only file."""

    def __init__(self, root, train=True, transform=None, download=False):
        del train, transform
        file = Path(root) / "data.txt"
        if download and not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            with file.open("x") as stream:
                stream.write("first half, ")
                stream.flush()
                time.sleep(0.5)
                stream.write("second half")
        if not file.exists() or file.read_text() != "first half, second half":
            raise RuntimeError("Dataset not found or corrupted.")


def _use_slow_download(monkeypatch, data_path, **data):
    config = _build_config(
        data_path,
        {"datasource": "Torchvision", "dataset_name": "SlowDownload", **data},
    )
    monkeypatch.setattr(
        torchvision_ds, "datasets", types.SimpleNamespace(SlowDownload=_SlowDownload)
    )
    monkeypatch.setattr(torchvision_ds, "Config", lambda: config)


def _build_config(tmp_path, data_dict):
    """Construct a stub Config object exposing the expected attributes."""
    data_node = BaseConfig.node_from_dict(data_dict)
    params = {"data_path": str(tmp_path)}
    return types.SimpleNamespace(data=data_node, params=params)


def test_torchvision_datasource_supports_named_splits(monkeypatch, tmp_path):
    """Datasets exposing a `split` argument should map to the requested subsets."""

    class DummySplitDataset:
        def __init__(
            self,
            root,
            split="train",
            download=False,
            transform=None,
            target_transform=None,
        ):
            self.root = root
            self.split = split
            self.download = download
            self.transform = transform
            self.target_transform = target_transform
            self.labels = [0, 1]
            self.classes = ("cat", "dog")
            self.data = [0, 1]

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index], self.labels[index]

    stub_datasets = types.SimpleNamespace(DummySplitDataset=DummySplitDataset)
    dummy_config = _build_config(
        tmp_path,
        {
            "datasource": "Torchvision",
            "dataset_name": "DummySplitDataset",
            "download": False,
            "unlabeled_split": "unlabeled",
        },
    )

    monkeypatch.setattr(torchvision_ds, "datasets", stub_datasets)
    monkeypatch.setattr(torchvision_ds, "transforms", _StubTransforms())
    monkeypatch.setattr(torchvision_ds, "Config", lambda: dummy_config)

    datasource = torchvision_ds.DataSource(
        train_transform="train_tx", test_transform="test_tx"
    )

    assert datasource.trainset is not None
    assert datasource.trainset.split == "train"
    assert datasource.trainset.transform == "train_tx"
    assert datasource.trainset.download is False
    assert datasource.trainset.targets == [0, 1]

    assert datasource.testset is not None
    assert datasource.testset.split == "test"
    assert datasource.testset.transform == "test_tx"
    assert datasource.testset.download is False

    unlabeled = datasource.get_unlabeled_set()
    assert unlabeled is not None
    assert unlabeled.split == "unlabeled"
    assert unlabeled.transform == "train_tx"

    # Metadata helpers should fallback to available attributes.
    assert datasource.classes() == ["cat", "dog"]
    assert datasource.targets() == [0, 1]


def test_torchvision_datasource_supports_boolean_splits_and_kwargs(
    monkeypatch, tmp_path
):
    """Datasets using boolean `train` splits should receive defaults and overrides."""

    class DummyBoolDataset:
        def __init__(
            self,
            root,
            train=True,
            download=False,
            transform=None,
            sample_rate=1.0,
        ):
            self.root = root
            self.train = train
            self.download = download
            self.transform = transform
            self.sample_rate = sample_rate
            self.targets = [int(train)] * 3
            self.classes = ("neg", "pos")

        def __len__(self):
            return len(self.targets)

        def __getitem__(self, index):
            return index, self.targets[index]

    stub_datasets = types.SimpleNamespace(DummyBoolDataset=DummyBoolDataset)
    dummy_config = _build_config(
        tmp_path,
        {
            "datasource": "Torchvision",
            "dataset_name": "DummyBoolDataset",
            "download": True,
            "train_kwargs": {"sample_rate": 0.5},
            "test_kwargs": {"sample_rate": 0.25},
        },
    )

    monkeypatch.setattr(torchvision_ds, "datasets", stub_datasets)
    monkeypatch.setattr(torchvision_ds, "transforms", _StubTransforms())
    monkeypatch.setattr(torchvision_ds, "Config", lambda: dummy_config)

    datasource = torchvision_ds.DataSource()

    assert datasource.trainset is not None
    assert datasource.trainset.train is True
    # The first try, without a download, found the data.
    assert datasource.trainset.download is False
    assert datasource.trainset.sample_rate == 0.5

    assert datasource.testset is not None
    assert datasource.testset.train is False
    assert datasource.testset.download is False
    assert datasource.testset.sample_rate == 0.25
    assert datasource.testset.transform == "to_tensor"

    assert datasource.targets() == [1, 1, 1]
    assert datasource.classes() == ["neg", "pos"]


def test_torchvision_datasource_supports_deterministic_non_overlapping_subsets(
    monkeypatch, tmp_path
):
    """Subset configs should carve deterministic, disjoint slices from one split."""

    class DummyBoolDataset:
        def __init__(
            self,
            root,
            train=True,
            download=False,
            transform=None,
        ):
            self.root = root
            self.train = train
            self.download = download
            self.transform = transform
            self.targets = list(range(10))
            self.classes = ("neg", "pos")
            self.data = list(range(10))

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index], self.targets[index]

    stub_datasets = types.SimpleNamespace(DummyBoolDataset=DummyBoolDataset)
    dummy_config = _build_config(
        tmp_path,
        {
            "datasource": "Torchvision",
            "dataset_name": "DummyBoolDataset",
            "download": False,
            "unlabeled_split": "train",
            "train_subset": {"seed": 7, "start": 2, "size": 4},
            "unlabeled_subset": {"seed": 7, "start": 0, "size": 2},
        },
    )

    monkeypatch.setattr(torchvision_ds, "datasets", stub_datasets)
    monkeypatch.setattr(torchvision_ds, "transforms", _StubTransforms())
    monkeypatch.setattr(torchvision_ds, "Config", lambda: dummy_config)

    datasource = torchvision_ds.DataSource()

    expected_indices = torch.randperm(
        10, generator=torch.Generator().manual_seed(7)
    ).tolist()
    assert datasource.trainset is not None
    assert datasource.trainset.indices == expected_indices[2:6]
    assert datasource.get_unlabeled_set().indices == expected_indices[:2]
    assert datasource.trainset is not None
    assert set(datasource.trainset.indices).isdisjoint(
        datasource.get_unlabeled_set().indices
    )
    assert datasource.targets() == [3, 4, 1, 7]
    assert datasource.get_unlabeled_set().targets == [5, 0]
    assert datasource.classes() == ["neg", "pos"]


def test_torchvision_datasource_celeba_defaults(monkeypatch, tmp_path):
    """CelebA has its own defaults, including the targets."""

    class CelebA(_DummyCelebA):
        """Named to match torchvision's CelebA dataset."""

    stub_datasets = types.SimpleNamespace(CelebA=CelebA)
    dummy_config = _build_config(
        tmp_path,
        {
            "datasource": "Torchvision",
            "dataset_name": "CelebA",
        },
    )

    monkeypatch.setattr(torchvision_ds, "datasets", stub_datasets)
    monkeypatch.setattr(torchvision_ds, "Config", lambda: dummy_config)

    datasource = torchvision_ds.DataSource()

    assert datasource.trainset is not None
    assert datasource.testset is not None
    assert datasource.trainset.target_type == ["attr", "identity"]
    assert isinstance(datasource.trainset.transform, tv_transforms.Compose)
    resize = datasource.trainset.transform.transforms[0]
    assert isinstance(resize, tv_transforms.Resize)
    assert resize.size == 64
    assert (
        datasource.trainset.target_transform is torchvision_ds._celeba_target_transform
    )
    assert (
        datasource.testset.target_transform is torchvision_ds._celeba_target_transform
    )
    assert datasource.targets() == [0, 1, 2]
    assert datasource.classes()[0] == "Celebrity #0"
    _, label = datasource.trainset[1]
    assert isinstance(label, torch.Tensor)
    assert label.shape == (2,)


def test_torchvision_datasource_celeba_respects_config(monkeypatch, tmp_path):
    """Configuration overrides for CelebA targets and image size should be honoured."""

    class CelebA(_DummyCelebA):
        """Named to match torchvision's CelebA dataset."""

    stub_datasets = types.SimpleNamespace(CelebA=CelebA)
    dummy_config = _build_config(
        tmp_path,
        {
            "datasource": "Torchvision",
            "dataset_name": "CelebA",
            "celeba_img_size": 32,
            "celeba_targets": {"attr": True, "identity": False},
        },
    )

    monkeypatch.setattr(torchvision_ds, "datasets", stub_datasets)
    monkeypatch.setattr(torchvision_ds, "Config", lambda: dummy_config)

    datasource = torchvision_ds.DataSource()

    assert datasource.trainset is not None
    assert datasource.trainset.target_type == ["attr"]
    resize = datasource.trainset.transform.transforms[0]
    assert isinstance(resize, tv_transforms.Resize)
    assert resize.size == 32
    assert datasource.classes() == ["Celebrity #0", "Celebrity #1", "Celebrity #2"]
    assert datasource.targets() == [0, 1, 2]
    _, label = datasource.trainset[1]
    assert isinstance(label, torch.Tensor)
    assert label.shape == (1,)


def test_torchvision_datasource_celeba_identity_only(monkeypatch, tmp_path):
    """When only identities are requested, labels should be scalar indices."""

    class CelebA(_DummyCelebA):
        """Named to match torchvision's CelebA dataset."""

    stub_datasets = types.SimpleNamespace(CelebA=CelebA)
    dummy_config = _build_config(
        tmp_path,
        {
            "datasource": "Torchvision",
            "dataset_name": "CelebA",
            "dataset_kwargs": {"target_type": ["attr", "identity"]},
            "celeba_targets": {"attr": False, "identity": True},
        },
    )

    monkeypatch.setattr(torchvision_ds, "datasets", stub_datasets)
    monkeypatch.setattr(torchvision_ds, "Config", lambda: dummy_config)

    datasource = torchvision_ds.DataSource()

    assert datasource.trainset is not None
    _, label = datasource.trainset[2]
    assert isinstance(label, int)
    assert label == 2


@pytest.mark.parametrize("linked", [False, True])
def test_clients_can_download_the_same_dataset_at_once(monkeypatch, tmp_path, linked):
    """A client waits for the files that another one is still writing."""
    data_path = tmp_path / "data"
    if linked:
        (tmp_path / "disk").mkdir()
        data_path.symlink_to(tmp_path / "disk")
    _use_slow_download(monkeypatch, data_path)

    with ThreadPoolExecutor(2) as pool:
        clients = [pool.submit(torchvision_ds.DataSource) for _ in range(2)]
    for client in clients:
        assert client.result().trainset is not None


@pytest.mark.parametrize(
    "script", ["examples/basic/basic.py", "examples/customized/custom_client.py"]
)
def test_example_clients_share_the_mnist_download(temp_config, monkeypatch, script):
    monkeypatch.setattr(torchvision_ds.datasets, "MNIST", _SlowDownload)
    source = runpy.run_path(str(Path(__file__).parents[2] / script))["DataSource"]
    with ThreadPoolExecutor(2) as pool:
        clients = [pool.submit(source) for _ in range(2)]
    for client in clients:
        assert client.result().get_test_set() is not None


def test_clients_load_complete_files_together(monkeypatch, tmp_path):
    """Only a download makes the other clients wait."""
    (tmp_path / "data.txt").write_text("first half, second half")
    _use_slow_download(monkeypatch, tmp_path, load_test=False)
    together = threading.Barrier(2)

    class LoadedTogether(_SlowDownload):
        def __init__(self, root, train=True, transform=None, download=False):
            super().__init__(root, train, transform, download)
            together.wait(timeout=5)

    monkeypatch.setattr(torchvision_ds.datasets, "SlowDownload", LoadedTogether)
    with ThreadPoolExecutor(2) as pool:
        clients = [pool.submit(torchvision_ds.DataSource) for _ in range(2)]
    for client in clients:
        assert client.result().trainset is not None


def test_dataset_errors_reach_the_user(monkeypatch, tmp_path):
    """The first try, without a download, must not hide a real error."""
    (tmp_path / "data.txt").write_text("corrupted")
    _use_slow_download(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="not found or corrupted"):
        torchvision_ds.DataSource()

    _use_slow_download(monkeypatch, tmp_path, train_kwargs={"wrong": 1})
    with pytest.raises(TypeError, match="wrong"):
        torchvision_ds.DataSource()


@pytest.mark.parametrize("download", [False, True])
def test_complete_dataset_loads_from_a_read_only_folder(
    monkeypatch, tmp_path, download
):
    """`download = true` is the default, also for a shared folder."""
    (tmp_path / "data.txt").write_text("first half, second half")
    tmp_path.chmod(0o555)
    try:
        _use_slow_download(monkeypatch, tmp_path, download=download)
        assert torchvision_ds.DataSource().trainset is not None
    finally:
        tmp_path.chmod(0o755)


def test_no_lock_file_without_a_download(monkeypatch, tmp_path):
    """Loading existing files leaves the data folder as it is."""
    (tmp_path / "data.txt").write_text("first half, second half")
    _use_slow_download(monkeypatch, tmp_path, download=False)
    torchvision_ds.DataSource()
    assert [file.name for file in tmp_path.iterdir()] == ["data.txt"]
