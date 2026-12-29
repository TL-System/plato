"""Server for homomorphic-encrypted FedAvg aggregation."""

import logging
from typing import Protocol, cast

import torch

from plato.config import Config
from plato.servers import fedavg
from plato.servers.strategies.aggregation import FedAvgHEAggregationStrategy
from plato.servers.strategies.aggregation.fedavg import validate_aggregation_inputs
from plato.utils import homo_enc


class ZeroCapableTrainer(Protocol):
    """Protocol for trainers that expose a zeros factory method."""

    model: torch.nn.Module

    def zeros(self, shape): ...


class Server(fedavg.Server):
    """
    Federated learning server using federated averaging to aggregate updates after homomorphic
    encryption.
    """

    def __init__(
        self,
        model=None,
        datasource=None,
        algorithm=None,
        trainer=None,
        callbacks=None,
        aggregation_strategy=None,
        client_selection_strategy=None,
    ):
        if Config().args.resume:
            raise SystemExit(
                "Encrypted runs cannot be resumed: their checkpoints have the initial "
                "weights. Start the run again without --resume."
            )
        if aggregation_strategy is None:
            aggregation_strategy = FedAvgHEAggregationStrategy()

        super().__init__(
            model=model,
            datasource=datasource,
            algorithm=algorithm,
            trainer=trainer,
            callbacks=callbacks,
            aggregation_strategy=aggregation_strategy,
            client_selection_strategy=client_selection_strategy,
        )

        # Keep the composable server context intact; store CKKS context separately.
        self.he_context = homo_enc.get_ckks_context()
        self.encrypted_model = None
        self.model_size = 0

    def configure(self) -> None:
        """Initialize the public model and require client-side evaluation."""
        if getattr(Config().server, "do_test", True) or not getattr(
            Config().clients, "do_test", False
        ):
            raise ValueError(
                "HE requires server.do_test = false and clients.do_test = true."
            )
        super().configure()
        logging.warning(
            "HE server checkpoints and the final model retain the initial weights. "
            "Encrypted runs cannot be resumed."
        )
        trainer = cast(ZeroCapableTrainer, self.require_trainer())
        extract_model = trainer.model.cpu().state_dict()

        self.model_size = sum(weight.numel() for weight in extract_model.values())
        self.encrypted_model = homo_enc.encrypt_weights(
            extract_model, True, self.he_context, []
        )

    def customize_server_payload(self, payload):
        """Send the serialized aggregate to the next clients."""
        return self.encrypted_model

    def _fedavg_hybrid(self, updates, weights_received):
        """Aggregate the model updates in the hybrid form of encrypted and unencrypted weights."""
        validate_aggregation_inputs(updates, weights_received)
        for payload in weights_received:
            homo_enc.validate_encrypted_model(payload, self.model_size)
        total_samples = sum(update.report.num_samples for update in updates)
        if total_samples == 0:
            return self.encrypted_model
        trainer = cast(ZeroCapableTrainer, self.require_trainer())
        deserialized = [
            homo_enc.deserialize_weights(payload, self.he_context)
            for payload in weights_received
        ]
        for payload in deserialized:
            homo_enc.validate_encrypted_model(payload, self.model_size)
        unencrypted_weights = [
            homo_enc.extract_encrypted_model(x)[0] for x in deserialized
        ]
        encrypted_weights = [
            homo_enc.extract_encrypted_model(x)[1] for x in deserialized
        ]
        # Assert the encrypted weights from all clients are aligned
        indices = [homo_enc.extract_encrypted_model(x)[2] for x in deserialized]
        for i in range(1, len(indices)):
            if indices[i] != indices[0]:
                raise ValueError("HE encrypted masks must align across clients.")
        encrypt_indices = indices[0]

        # Extract the total number of samples
        self.total_samples = total_samples

        # Perform weighted averaging on unencrypted and encrypted weights
        unencrypted_avg_update = trainer.zeros(unencrypted_weights[0].size)
        encrypted_avg_update = None

        for i, (unenc_w, enc_w) in enumerate(
            zip(unencrypted_weights, encrypted_weights)
        ):
            report = updates[i].report
            num_samples = report.num_samples

            if isinstance(unenc_w, torch.Tensor):
                unenc_tensor = unenc_w.to(
                    device=unencrypted_avg_update.device,
                    dtype=unencrypted_avg_update.dtype,
                )
            else:
                unenc_tensor = torch.tensor(
                    unenc_w,
                    dtype=unencrypted_avg_update.dtype,
                    device=unencrypted_avg_update.device,
                )

            unencrypted_avg_update += unenc_tensor * (num_samples / self.total_samples)
            if enc_w is not None:
                if encrypted_avg_update is None:
                    encrypted_avg_update = enc_w * 0
                encrypted_avg_update += enc_w * (num_samples / self.total_samples)

        return homo_enc.wrap_encrypted_model(
            unencrypted_avg_update.detach().cpu().numpy(),
            encrypted_avg_update.serialize()
            if encrypted_avg_update is not None
            else None,
            encrypt_indices,
        )
