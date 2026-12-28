"""
A self-supervised federated learning trainer with Calibre.
"""

import logging
import os
from collections.abc import Callable

import torch
from calibre_dataloader_strategy import CalibreDataLoaderStrategy
from calibre_loss import CalibreLoss
from calibre_lr_scheduler_strategy import CalibreLRSchedulerStrategy
from calibre_optimizer_strategy import CalibreOptimizerStrategy
from clustering import kmeans_clustering

from plato.config import Config
from plato.trainers import loss_criterion
from plato.trainers.composable import ComposableTrainer
from plato.trainers.self_supervised_learning import knn_reference_set
from plato.trainers.strategies.base import (
    LossCriterionStrategy,
    ModelUpdateStrategy,
    TrainingContext,
)


class CalibreLossStrategy(LossCriterionStrategy):
    """
    Loss strategy for Calibre that computes the Calibre loss with auxiliary losses.
    """

    def __init__(self):
        """Initialize the Calibre loss strategy."""
        self._calibre_loss: CalibreLoss | None = None
        self._personalization_loss: (
            Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None
        ) = None

    def setup(self, context: TrainingContext):
        """Initialize the Calibre loss criterion."""
        # Get the main loss criterion
        loss_criterion_name = (
            Config().trainer.loss_criterion
            if hasattr(Config.trainer, "loss_criterion")
            else "CrossEntropyLoss"
        )
        loss_criterion_params = (
            Config().parameters.loss_criterion._asdict()
            if hasattr(Config.parameters, "loss_criterion")
            else {}
        )

        # Get the auxiliary losses which are regularizers in the objective function
        auxiliary_losses = (
            Config().algorithm.auxiliary_loss_criterions
            if hasattr(Config.algorithm, "auxiliary_loss_criterions")
            else []
        )
        auxiliary_loss_params = (
            Config().algorithm.auxiliary_loss_criterions_param._asdict()
            if hasattr(Config.algorithm, "auxiliary_loss_criterions_param")
            else {}
        )

        # Get the weight for these losses
        losses_weight = (
            Config().algorithm.losses_weight
            if hasattr(Config.algorithm, "losses_weight")
            else {}
        )

        device = context.device if context.device is not None else Config().device()
        self._calibre_loss = CalibreLoss(
            main_loss=loss_criterion_name,
            main_loss_params=loss_criterion_params,
            auxiliary_losses=auxiliary_losses,
            auxiliary_loss_params=auxiliary_loss_params,
            losses_weight=losses_weight,
            device=device,
        )

        # Prepare personalization loss if the downstream stage is enabled
        personalization_cfg = getattr(Config().algorithm, "personalization", None)
        if personalization_cfg is not None and hasattr(
            personalization_cfg, "loss_criterion"
        ):
            personalization_loss_name = personalization_cfg.loss_criterion
            personalization_loss_params = {}
            if hasattr(Config().parameters, "personalization") and hasattr(
                Config().parameters.personalization, "loss_criterion"
            ):
                personalization_loss_params = (
                    Config().parameters.personalization.loss_criterion._asdict()
                )

            self._personalization_loss = loss_criterion.get(
                loss_criterion=personalization_loss_name,
                loss_criterion_params=personalization_loss_params,
            )

    def compute_loss(self, outputs, labels, context: TrainingContext):
        """Compute Calibre loss."""
        if context.current_round > Config().trainer.rounds:
            if self._personalization_loss is None:
                raise RuntimeError(
                    "Personalization loss is not configured but personalization "
                    "phase was triggered."
                )
            local_layers = context.state.get("local_layers")
            if local_layers is None:
                raise RuntimeError(
                    "Local personalization layers are not available in context."
                )
            if not callable(local_layers):
                raise TypeError("Local personalization layers must be callable.")
            logits = local_layers(outputs)

            personalization_loss = self._personalization_loss
            if personalization_loss is None:
                raise RuntimeError("Personalization loss criterion is unavailable.")
            return personalization_loss(logits, labels)

        calibre_loss = self._calibre_loss
        if calibre_loss is None:
            raise RuntimeError("Calibre loss criterion is not initialized.")
        if isinstance(outputs, (list, tuple)):
            return calibre_loss(*outputs, labels=labels)
        else:
            return calibre_loss(outputs, labels=labels)


class CalibreDivergenceStrategy(ModelUpdateStrategy):
    """
    Model update strategy that computes and saves divergence rate after training.
    """

    def compute_divergence_rate(self, encodings, device):
        """
        Compute the divergence rate, which is the normalized distance between the points
        and the corresponding centroid.
        """
        cluster_ids_x, cluster_centers = kmeans_clustering(encodings, n_clusters=10)
        cluster_ids = torch.unique(cluster_ids_x, return_counts=False)
        cluster_divergence = torch.zeros(size=(len(cluster_ids),), device=device)
        for cluster_id in cluster_ids:
            cluster_center = cluster_centers[cluster_id]
            cluster_elems = encodings[cluster_ids_x == cluster_id]
            distance = torch.norm(cluster_elems - cluster_center, dim=1)
            divergence = torch.mean(distance)
            cluster_divergence[cluster_id] = divergence

        return torch.mean(cluster_divergence)

    def on_train_end(self, context: TrainingContext):
        """
        Compute divergence rate based on the learned features of local samples
        after training. The computed value will be saved to disk to be loaded
        when the client sends it to the server.
        """
        # Get personalized trainset from context state
        personalized_trainset = context.state.get("personalized_trainset")
        sampler = context.state.get("sampler")

        if personalized_trainset is None:
            logging.warning(
                "[Client #%d] No personalized trainset found in context.",
                context.client_id,
            )
            return

        # Handle Plato Sampler objects that have a get() method
        if sampler is not None and hasattr(sampler, "get") and callable(sampler.get):
            sampler = sampler.get()

        personalized_train_loader = torch.utils.data.DataLoader(
            dataset=personalized_trainset,
            shuffle=False,
            batch_size=10,
            sampler=sampler,
        )

        logging.info("[Client #%d] Computing the divergence rate.", context.client_id)

        sample_encodings = None

        device = context.device or torch.device("cpu")
        model = context.model
        if model is None:
            raise RuntimeError("Training context does not provide a model.")
        encoder_module = getattr(model, "encoder", None)
        if not callable(encoder_module):
            raise AttributeError("Context model does not expose a callable encoder.")

        with torch.no_grad():
            for examples, _ in personalized_train_loader:
                examples = examples.to(device)
                features = encoder_module(examples)

                sample_encodings = (
                    features
                    if sample_encodings is None
                    else torch.cat((sample_encodings, features), dim=0)
                )

        if sample_encodings is None:
            logging.warning(
                "[Client #%d] Unable to compute divergence rate; no samples available.",
                context.client_id,
            )
            return

        divergence_rate = self.compute_divergence_rate(sample_encodings, device)

        # Save the divergence
        model_path = Config().params["model_path"]
        filename = f"client_{context.client_id}_divergence_rate.pth"
        save_path = os.path.join(model_path, filename)

        torch.save(divergence_rate.detach().cpu(), save_path)


class Trainer(ComposableTrainer):
    """
    A trainer with Calibre, which computes Calibre's loss and computes the
    divergence of clusters, showing the normalized distance between the points
    and the centroid.
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize the Calibre trainer with composition-based strategies.

        Args:
            model: The neural network model to train
            callbacks: Optional list of callback handlers
        """
        super().__init__(
            model=model,
            callbacks=callbacks,
            loss_strategy=CalibreLossStrategy(),
            optimizer_strategy=CalibreOptimizerStrategy(),
            lr_scheduler_strategy=CalibreLRSchedulerStrategy(),
            model_update_strategy=CalibreDivergenceStrategy(),
            data_loader_strategy=CalibreDataLoaderStrategy(),
        )

        # Datasets for personalization (required by SSL client)
        self.personalized_trainset = None
        self.personalized_testset = None

        # Define the personalized model (local layers)
        # This is initialized after the model is available in setup
        self.local_layers = None

    def set_personalized_datasets(self, trainset, testset):
        """
        Set the personalized trainset and testset.

        This method is called by the SSL client to provide datasets
        for the personalization phase.

        Args:
            trainset: Training dataset for personalization
            testset: Test dataset for personalization
        """
        self.personalized_trainset = trainset
        self.personalized_testset = testset

    def collect_encodings(self, data_loader):
        """Collect encodings of the data by using self.model encoder."""
        if self.model is None or self.device is None:
            raise RuntimeError("Trainer model and device must be initialized.")

        model = self.model
        device = self.device
        encoder_module = getattr(model, "encoder", None)
        if not callable(encoder_module):
            raise AttributeError("Trainer model does not expose a callable encoder.")

        samples_encoding = None
        samples_label = None
        model.eval()
        model.to(device)

        for examples, labels in data_loader:
            examples, labels = examples.to(device), labels.to(device)
            with torch.no_grad():
                features = encoder_module(examples)
                if samples_encoding is None:
                    samples_encoding = features
                else:
                    samples_encoding = torch.cat([samples_encoding, features], dim=0)
                if samples_label is None:
                    samples_label = labels
                else:
                    samples_label = torch.cat([samples_label, labels], dim=0)

        return samples_encoding, samples_label

    def test_model(self, config, testset, sampler=None, **kwargs):
        """
        Test the model using KNN during SSL phase, encoder+local_layers during personalization.

        Args:
            config: Configuration dictionary
            testset: Test dataset
            sampler: Optional sampler
            **kwargs: Additional arguments

        Returns:
            Test accuracy
        """
        batch_size = config["batch_size"]

        # Handle Plato Sampler objects
        if sampler is not None and hasattr(sampler, "get") and callable(sampler.get):
            sampler = sampler.get()

        if self.current_round > Config().trainer.rounds:
            # Personalization phase: Test with encoder + local_layers
            if self.local_layers is None:
                logging.warning(
                    "[Client #%d] No local_layers for testing.", self.client_id
                )
                self.accuracy = 0.0
                return 0.0

            if self.model is None or self.device is None:
                raise RuntimeError("Trainer model and device must be initialized.")
            if not hasattr(self.model, "encoder") or not callable(self.model.encoder):
                raise AttributeError(
                    "Trainer model does not expose a callable encoder."
                )

            self.local_layers.eval()
            self.local_layers.to(self.device)

            self.model.eval()
            self.model.to(self.device)

            test_loader = torch.utils.data.DataLoader(
                testset, batch_size=batch_size, shuffle=False, sampler=sampler
            )

            correct = 0
            total = 0

            with torch.no_grad():
                for examples, labels in test_loader:
                    examples, labels = examples.to(self.device), labels.to(self.device)

                    # Use encoder to extract features, then classify with local_layers
                    features = self.model.encoder(examples)
                    outputs = self.local_layers(features)

                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            accuracy = correct / total if total > 0 else 0.0
            self.accuracy = accuracy
            return accuracy
        else:
            # SSL phase: Test with KNN classifier
            # For SSL, the way to test the trained model before personalization is
            # to use KNN as a classifier to evaluate the extracted features.

            logging.info("[Client #%d] Testing the model with KNN.", self.client_id)

            if self.personalized_trainset is None:
                logging.warning(
                    "[Client #%d] No personalized trainset for KNN evaluation.",
                    self.client_id,
                )
                self.accuracy = 0.0
                return 0.0
            if self.model is None or self.device is None:
                raise RuntimeError("Trainer model and device must be initialized.")

            # Get the training loader and test loader
            train_loader = torch.utils.data.DataLoader(
                dataset=knn_reference_set(self.personalized_trainset, testset),
                shuffle=False,
                batch_size=batch_size,
                sampler=sampler,
            )
            test_loader = torch.utils.data.DataLoader(
                testset, batch_size=batch_size, shuffle=False, sampler=sampler
            )

            # For evaluating self-supervised performance, we need to calculate
            # distance between training samples and testing samples.
            train_encodings, train_labels = self.collect_encodings(train_loader)
            test_encodings, test_labels = self.collect_encodings(test_loader)

            # Build KNN and perform the prediction
            distances = torch.cdist(test_encodings, train_encodings, p=2)
            knn = distances.topk(1, largest=False)
            nearest_idx = knn.indices
            predicted_labels = train_labels[nearest_idx].view(-1)
            test_labels = test_labels.view(-1)

            # Compute the accuracy
            num_correct = torch.sum(predicted_labels == test_labels).item()
            accuracy = num_correct / len(test_labels)

            self.accuracy = accuracy
            return accuracy

    def train(self, trainset, sampler, **kwargs):
        """
        Train the model and store necessary data in context for divergence computation.

        Args:
            trainset: Training dataset
            sampler: Data sampler for this client
            **kwargs: Additional arguments including personalized_trainset

        Returns:
            Training time in seconds
        """
        # Initialize local_layers only during personalization rounds
        if self.current_round > Config().trainer.rounds and hasattr(
            self.model, "encoder"
        ):
            if self.local_layers is None:
                from plato.models import registry as models_registry

                model_params = Config().parameters.personalization.model._asdict()
                model_params["input_dim"] = self.model.encoder.encoding_dim
                model_params["output_dim"] = model_params["num_classes"]
                self.local_layers = models_registry.get(
                    model_name=Config().algorithm.personalization.model_name,
                    model_type=Config().algorithm.personalization.model_type,
                    model_params=model_params,
                )

            if self.local_layers is not None:
                self.local_layers.to(self.device)
                self.local_layers.train()
                self.context.state["local_layers"] = self.local_layers
        else:
            self.context.state.pop("local_layers", None)

        # Store personalized trainset and sampler in context for divergence computation
        if self.personalized_trainset is not None:
            self.context.state["personalized_trainset"] = self.personalized_trainset
            self.context.state["sampler"] = sampler

        # Call parent train method
        return super().train(trainset, sampler, **kwargs)
