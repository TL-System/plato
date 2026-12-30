"""
A federated learning algorithm using split learning.

Reference:

Vepakomma, et al., "Split Learning for Health: Distributed Deep Learning without Sharing
Raw Patient Data," in Proc. AI for Social Good Workshop, affiliated with ICLR 2018.

https://arxiv.org/pdf/1812.00564.pdf

Chopra, Ayush, et al. "AdaSplit: Adaptive Trade-offs for Resource-constrained Distributed
Deep Learning." arXiv preprint arXiv:2112.01637 (2021).

https://arxiv.org/pdf/2112.01637.pdf
"""

import logging
import time
from collections.abc import Mapping
from typing import Any, Protocol, cast

from torch import Tensor
from torch.utils.data import SequentialSampler

from plato.algorithms import fedavg
from plato.config import Config
from plato.datasources import feature_dataset
from plato.samplers import all_inclusive


class SplitLearningTrainerProtocol(Protocol):
    """Protocol capturing the trainer interface required by split learning."""

    device: Any
    client_id: int

    def get_train_samples(self, batch_size: int, dataset, sampler): ...

    def forward_to_intermediate_feature(self, inputs, targets) -> tuple[Any, Any]: ...

    def retrieve_train_samples(self): ...

    def load_gradients(self, gradients) -> None: ...

    def train_model(self, config, trainset, sampler): ...


class Algorithm(fedavg.Algorithm):
    """The PyTorch-based split learning algorithm, used by both the client and the
    server.
    """

    def extract_features(self, dataset, sampler):
        """Extracting features using layers before the cut_layer."""
        model = self.require_model()
        trainer = cast(SplitLearningTrainerProtocol, self.require_trainer())

        model.to(trainer.device)
        model.train()

        tic = time.perf_counter()

        features_dataset = []

        inputs, targets = trainer.get_train_samples(
            Config().trainer.batch_size, dataset, sampler
        )
        inputs = inputs.to(trainer.device)
        targets = targets.to(trainer.device)
        outputs, targets = trainer.forward_to_intermediate_feature(inputs, targets)
        features_dataset.append((outputs, targets))

        toc = time.perf_counter()
        logging.warning(
            "[Client #%d] Features extracted from %s examples in %.2f seconds.",
            self.client_id,
            Config().trainer.batch_size,
            toc - tic,
        )

        return features_dataset, toc - tic

    def complete_train(self, gradients):
        """Update the model on the client/device with the gradients received
        from the server.
        """
        tic = time.perf_counter()
        trainer = cast(SplitLearningTrainerProtocol, self.require_trainer())

        # Retrieve the training samples and let trainer do the training
        samples, sampler = trainer.retrieve_train_samples()
        trainer.load_gradients(gradients)
        self.train(samples, sampler)

        toc = time.perf_counter()
        logging.warning(
            "[Client #%d] Training completed in %.2f seconds.",
            self.client_id,
            toc - tic,
        )

        return toc - tic

    def train(self, trainset, sampler):
        """General training method that trains model with provided trainset and sampler."""
        trainer = cast(SplitLearningTrainerProtocol, self.require_trainer())
        dataset = feature_dataset.FeatureDataset(trainset.feature_dataset)
        if isinstance(sampler, all_inclusive.Sampler):
            # A returned gradient must correspond to the same row of the sent batch.
            sampler = SequentialSampler(dataset)
        # This process holds the client's forward graph and both sides' optimizers.
        trainer.train_model(Config().trainer._asdict(), dataset, sampler)

    def _front_state(self) -> dict[str, Tensor]:
        """Select the parameters and buffers through the cut, before copying."""
        model = self.require_model()
        layers = getattr(model, "layers", ())
        cut = getattr(model, "cut_layer", None)
        if cut not in layers:
            raise ValueError("The split model's cut_layer must be in its layers.")
        client_layers = set(layers[: layers.index(cut) + 1])
        front = {}
        back = set()
        for name, tensor in model.state_dict(keep_vars=True).items():
            if name.partition(".")[0] in client_layers:
                front[name] = tensor
            else:
                back.add(id(tensor))

        # Loading either side of a tie across the cut would change the other.
        if any(id(tensor) in back for tensor in front.values()):
            raise ValueError("A split model cannot share tensors across the cut.")
        return {name: front[name] for name in self._weight_names(model, front)}

    def extract_front_weights(self) -> dict[str, Tensor]:
        """Copy only the client's part of the model for the last reply."""
        weights = {
            name: self._to_transport_tensor(tensor, name)
            for name, tensor in self._front_state().items()
        }
        self._assert_payload_size(weights, source="Extracted")
        return weights

    def update_weights_before_cut(self, weights: Mapping[str, Tensor]) -> None:
        """Load exactly the client's layers and keep the server's trained layers."""
        weights = self._as_state_mapping(weights, "Split learning weights")
        if weights.keys() != self._front_state().keys():
            raise ValueError("Split learning requires exactly the front layer weights.")
        self.load_weights(weights)
