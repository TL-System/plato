"""Worker IDs for launch, registration and routing to an edge server."""

from plato.config import Config


def check_edge_requests() -> None:
    """Refuse requests that an edge cannot answer, before starting workers."""
    config = Config()
    if getattr(config.server, "request_update", False):
        raise ValueError(
            "Cross-silo training cannot use server.request_update because edge "
            "servers have no epoch snapshots."
        )
    sampler = getattr(config.data, "testset_sampler", None)
    if getattr(config.server, "edge_do_test", False) and sampler in (
        "distribution_noniid",
        "label_quantity_noniid",
        "mixed_label_quantity_noniid",
        "sample_quantity_noniid",
    ):
        raise ValueError(
            f'data.testset_sampler = "{sampler}" has partitions only for clients, '
            'so use "iid" for edge tests.'
        )


def edge_ids() -> range:
    """Edge servers are numbered after the last logical client."""
    first = Config().clients.total_clients + 1
    return range(first, first + Config().algorithm.total_silos)


def silo(total: int, edge_id: int) -> range:
    """Divide IDs evenly, giving the first silos one extra ID when needed."""
    edges = edge_ids()
    index = edges.index(edge_id)
    size, extra = divmod(total, len(edges))
    first = 1 + index * size + min(index, extra)
    return range(first, first + size + (index < extra))


def client_ids() -> range:
    """IDs of the workers or devices that can connect to this server."""
    config = Config()
    count = config.clients.per_round
    if getattr(config.server, "disable_clients", False):
        count = config.clients.total_clients
    elif hasattr(config.trainer, "max_concurrency"):
        limit = config.trainer.max_concurrency * max(1, config.gpu_count())
        if getattr(config.algorithm, "cross_silo", False):
            limit *= config.algorithm.total_silos
        count = min(count, limit)
    if config.is_edge_server():
        return silo(count, config.args.id)
    return range(1, count + 1)
