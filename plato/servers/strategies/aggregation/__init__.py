"""
Aggregation strategies package.

Each strategy is defined in its own module for clarity.
"""

from plato.servers.strategies.aggregation.diloco import DiLoCoAggregationStrategy
from plato.servers.strategies.aggregation.fedasync import FedAsyncAggregationStrategy
from plato.servers.strategies.aggregation.fedavg import (
    FedAvgAggregationStrategy,
    FedAvgDeltaPayloadStrategy,
)
from plato.servers.strategies.aggregation.fedbuff import FedBuffAggregationStrategy
from plato.servers.strategies.aggregation.fednova import FedNovaAggregationStrategy
from plato.servers.strategies.aggregation.gan import FedAvgGanAggregationStrategy
from plato.servers.strategies.aggregation.he import FedAvgHEAggregationStrategy
from plato.servers.strategies.aggregation.hermes import HermesAggregationStrategy
from plato.servers.strategies.aggregation.pfedgraph import PFedGraphAggregationStrategy
from plato.servers.strategies.aggregation.port import PortAggregationStrategy
from plato.servers.strategies.aggregation.split_learning import (
    SplitLearningAggregationStrategy,
)

__all__ = [
    "DiLoCoAggregationStrategy",
    "FedAvgAggregationStrategy",
    "FedAvgDeltaPayloadStrategy",
    "FedBuffAggregationStrategy",
    "FedNovaAggregationStrategy",
    "FedAsyncAggregationStrategy",
    "PortAggregationStrategy",
    "HermesAggregationStrategy",
    "PFedGraphAggregationStrategy",
    "FedAvgGanAggregationStrategy",
    "FedAvgHEAggregationStrategy",
    "SplitLearningAggregationStrategy",
]
