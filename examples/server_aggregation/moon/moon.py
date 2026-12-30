"""
Entry point for running the MOON server aggregation example.
"""

from __future__ import annotations

import moon_server
from moon_client import MoonTrainingStrategy
from moon_model_factory import resolve_moon_model
from moon_trainer import Trainer

from plato.clients import simple
from plato.config import Config


def main():
    """Launch a Plato training session with the MOON algorithm."""
    model = resolve_moon_model()
    strategy = MoonTrainingStrategy(getattr(Config().algorithm, "history_size", 1))
    client = simple.Client(model=model, trainer=Trainer, training_strategy=strategy)
    server = moon_server.Server(model=model, callbacks=[strategy.history])
    server.run(client)


if __name__ == "__main__":
    main()
