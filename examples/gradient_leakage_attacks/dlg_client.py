"""A federated learning client for gradient leakage attacks."""

import pickle

from plato.clients.strategies.defaults import DefaultTrainingStrategy
from plato.config import Config


class DLGTrainingStrategy(DefaultTrainingStrategy):
    """Training strategy that appends ground-truth data for leakage validation."""

    async def train(self, context):
        report, outbound_payload = await super().train(context)

        file_path = f"{Config().params['model_path']}/{context.client_id}.pickle"
        with open(file_path, "rb") as handle:
            gt_data, gt_labels, target_grad = pickle.load(handle)

        outbound_payload = (outbound_payload, gt_data, gt_labels, target_grad)
        return report, outbound_payload
