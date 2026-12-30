"""
A self-supervised learning (SSL) client prepares a personalized datasource for
the personalization process, which will be performed after finishing the FL
training process with SSL.

Specifically, the conventional FL training process with SSL will train the model
with the datasource and objective function of SSL. Yet, the datasource used in
personalization should be one of supervised learning. Therefore, a client needs
to prepare the personalized datasource.
"""

from plato.clients import simple
from plato.clients.strategies.defaults import DefaultLifecycleStrategy, must_open
from plato.datasources import registry as datasources_registry


class SSLLifecycleStrategy(DefaultLifecycleStrategy):
    """Give the trainer the client's data for the personalization, too."""

    def load_data(self, context) -> None:
        """Open both data sources by the same rule."""
        super().load_data(context)
        if must_open(context.personalized_datasource, context.client_id):
            context.personalized_datasource = None
            context.personalized_datasource = datasources_registry.get(
                client_id=context.client_id
            )

    def allocate_data(self, context) -> None:
        super().allocate_data(context)
        context.trainer.set_personalized_datasets(
            context.personalized_datasource.get_train_set(),
            context.personalized_datasource.get_test_set(),
        )


class Client(simple.Client):
    """An SSL client to prepare the datasource for personalization."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        trainer_callbacks=None,
    ):
        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            trainer_callbacks=trainer_callbacks,
            lifecycle_strategy=SSLLifecycleStrategy(),
        )
        # The datasource used in personalization
        self.personalized_datasource = None
