"""Run one client selection method with the Favor 2 model and data split."""

import argparse
import sys
from pathlib import Path

import favor2
from favor2_data import DataSource
from favor2_server import check_config

from plato.clients import simple
from plato.config import Config
from plato.servers import fedavg


def run(method: str) -> None:
    """Use the original example implementations, including their client reports."""
    config = Config()
    check_config()
    data = config.data
    name = f"{data.dataset_name}_{data.concentration}_s{data.random_seed}_{method}"
    if "result_path" not in getattr(config, "results", {}):
        config.params["result_path"] = str(Path(config.params["result_path"]) / name)

    if method == "favor2":
        favor2.main()
        return

    model = favor2.start_model()
    # The sibling examples import their own modules by filename.
    if method in ("afl", "oort"):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / method))
    if method == "afl":
        import afl_server
        from afl_callbacks import AFLPreTrainingLossCallback
        from afl_client import AFLReportingStrategy

        server = afl_server.Server(model=model, datasource=DataSource)
        client = simple.Client(
            datasource=DataSource,
            trainer_callbacks=[AFLPreTrainingLossCallback],
            reporting_strategy=AFLReportingStrategy(),
        )
    elif method == "oort":
        import oort_server
        from oort_client import OortReportingStrategy
        from oort_trainer import Trainer

        server = oort_server.Server(model=model, datasource=DataSource, trainer=Trainer)
        client = simple.Client(
            datasource=DataSource,
            trainer=Trainer,
            reporting_strategy=OortReportingStrategy(),
        )
    elif method == "random":
        server = fedavg.Server(model=model, datasource=DataSource)
        client = simple.Client(datasource=DataSource)
    else:
        raise ValueError(f"Unknown selection method: {method}")
    server.run(client)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        usage="%(prog)s --method METHOD -c CONFIG [Plato options]"
    )
    parser.add_argument(
        "--method", required=True, choices=("favor2", "random", "afl", "oort")
    )
    args, sys.argv[1:] = parser.parse_known_args()
    run(args.method)
