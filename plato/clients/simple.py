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

        self.model = None
        self.datasource = None
        self.algorithm = None
        self.trainer = None
        self.trainset = None
        self.testset = None
        self.sampler = None
        self.testset_sampler = None

        # The strategies build the client from these
        self._context.custom_model = model
        self._context.custom_datasource = datasource
        self._context.custom_algorithm = algorithm
        self._context.custom_trainer = trainer
        self._context.trainer_callbacks = trainer_callbacks
        self._context.report_customizer = self.customize_report

        self.configure_strategies(
            lifecycle_strategy=lifecycle_strategy,
            payload_strategy=payload_strategy,
            training_strategy=training_strategy,
            reporting_strategy=reporting_strategy,
            communication_strategy=communication_strategy,
        )

    def configure(self) -> None:
        """Prepare this client for training using lifecycle strategies."""
        self.lifecycle_strategy.configure(self._context)
        self._sync_from_context(
            (
                "model",
                "trainer",
                "algorithm",
                "outbound_processor",
                "inbound_processor",
                "sampler",
                "testset_sampler",
            )
        )

    def _load_data(self) -> None:
        """Generate data sources using the configured lifecycle strategy."""
        self.lifecycle_strategy.load_data(self._context)
        self._sync_from_context(("datasource",))

    def _allocate_data(self) -> None:
        """Allocate train/test datasets via the lifecycle strategy."""
        self.lifecycle_strategy.allocate_data(self._context)
        self._sync_from_context(("trainset", "testset"))

    def _load_payload(self, server_payload) -> None:
        """Load inbound payload via the training strategy."""
        self.training_strategy.load_payload(self._context, server_payload)

    async def _train(self):
        """Run local training using the configured training strategy."""
        report, payload = await self.training_strategy.train(self._context)
        report = self.reporting_strategy.build_report(self._context, report)
        self._context.latest_report = report
        return report, payload

    def customize_report(self, report):
        """Customizes the report with any additional information."""
        return report
