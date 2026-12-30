"""
A basic federated learning client who sends weight updates to the server.
"""

from plato.clients import base, strategies


class Client(base.Client):
    """A basic federated learning client who composes default strategies."""

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        trainer_callbacks=None,
        *,
        lifecycle_strategy: strategies.LifecycleStrategy | None = None,
        payload_strategy: strategies.PayloadStrategy | None = None,
        training_strategy: strategies.TrainingStrategy | None = None,
        reporting_strategy: strategies.ReportingStrategy | None = None,
        communication_strategy: strategies.CommunicationStrategy | None = None,
    ) -> None:
        super().__init__(callbacks=callbacks)

        # The strategies build the client from these
        self.custom_model = model
        self.custom_datasource = datasource
        self.custom_algorithm = algorithm
        self.custom_trainer = trainer
        self.trainer_callbacks = trainer_callbacks

        self.configure_strategies(
            lifecycle_strategy=lifecycle_strategy,
            payload_strategy=payload_strategy,
            training_strategy=training_strategy,
            reporting_strategy=reporting_strategy,
            communication_strategy=communication_strategy,
        )
