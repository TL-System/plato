"""
A customized trainer for the federated unlearning baseline clustering algorithm.

This trainer uses the strategy pattern with a custom testing strategy
for clustered model evaluation using HuggingFace transformers.
"""

from plato.config import Config
from plato.trainers import huggingface


class ClusteredHuggingFaceTestingStrategy(huggingface.HuggingFaceTestingStrategy):
    """Test the model of each cluster on the same test set."""

    def test_clustered_models(
        self, testset, sampler, context, clustered_models, updated_cluster_ids
    ):
        """
        Separately perform model testing for all updated clusters.

        Args:
            testset: The test dataset
            sampler: Optional data sampler for the test set
            context: Training context with device, trainer, etc.
            clustered_models: dict mapping cluster IDs to model instances
            updated_cluster_ids: list/set of cluster IDs that were updated

        Returns:
            Dictionary mapping cluster IDs to perplexity values
        """
        config = Config().trainer._asdict()
        return {
            cluster_id: self.test_model(
                clustered_models[cluster_id], config, testset, sampler, context
            )
            for cluster_id in updated_cluster_ids
        }


class Trainer(huggingface.Trainer):
    """
    A federated learning trainer using the Knot algorithm with HuggingFace models.

    The server can directly access the testing strategy via:
        trainer.testing_strategy.test_clustered_models(...)
    """

    def __init__(self, model=None, callbacks=None):
        """
        Initialize the KNOT HuggingFace trainer.

        Args:
            model: The model to train (HuggingFace model)
            callbacks: List of callback classes or instances
        """
        super().__init__(
            model=model,
            callbacks=callbacks,
            testing_strategy=ClusteredHuggingFaceTestingStrategy(),
        )
