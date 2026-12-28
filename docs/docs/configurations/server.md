!!! example "type"
    The type of the server.

    - `fedavg` a Federated Averaging (FedAvg) server. `fedavg_lora` is another name for it.
    - `fedavg_cross_silo` a Federated Averaging server that handles cross-silo federated learning by interacting with edge servers rather than with clients directly. When this server is used, `algorithm.type` must be `fedavg`.
    - `fedavg_gan` a Federated Averaging server that handles Generative Adversarial Networks (GANs). See `network_to_sync` below.
    - `fedavg_he` aggregates encrypted model updates with the public CKKS context. Set `server.do_test = false`, `clients.do_test = true` and enable the client processors `model_decrypt` (inbound) and `model_encrypt` (outbound). Follow the [key setup instructions](../examples/algorithms/2. Homomorphic Encryption.md) before starting.
    - `diloco` a Federated Averaging server that treats the clients' average change as a gradient for an outer optimizer. See the `diloco` settings below.
    - `split_learning` trains the server layers on one client's features at a time. Set `clients.per_round = 1`. Each client sends its activations and labels to the server. When the client sends weights, the server uses `update_weights_before_cut` to merge all parameters and buffers through the cut layer, tests the assembled model and advances to the next client.
    - `fedavg_personalized` a personalized federated learning server that starts from a number of regular rounds of federated learning. In these regular rounds, only a subset of the total clients can be selected to perform the local update (the ratio of which is a configuration setting). After all regular rounds are completed, it starts one final round of personalization, where every client performs local training using its local dataset. This round does not change the global model: the final model is the one of the last regular round. An asynchronous run also waits for every client in this round. Before the round starts, it waits until no client is busy with a regular round. There is no time limit, but a client whose worker or device disconnects is no longer waited for. With the default `general.debug = true`, a lost local worker stops the run instead, as in every round. Updates from regular rounds that have not been aggregated by then are dropped.
    - `pfedgraph` a personalized federated learning server that aggregates models using an inferred collaboration graph and sends per-client aggregated weights.

!!! example "address"
    The address of the central server, such as `127.0.0.1`.

!!! example "port"
    The port number of the central server, such as `8000`.

!!! example "disable_clients"
    The default (`false`) launches local workers that can train as different
    logical clients. Set this to `true` on all peers to start clients separately.
    The server selects registered IDs, sends each assignment to its owner over
    the network, and ignores `trainer.max_concurrency` for admission and batching.
    A central server also skips launching edge servers and their clients.

    Start the server with `python plato.py -c X.toml` and each client with
    `python -m plato.client -c X.toml -i N -s host:port`. See the
    [deployment guide](../deployment.md#start-a-server-and-separate-devices).

    !!! warning "Trusted peers only"
        The wire format uses Python pickle. Only trusted peers may reach this port.

!!! example "device_wait_timeout"
    Maximum wait in seconds for a device to register after a round loses all
    participants with no completed reports. An available device can retry the
    same round. When the wait expires, the server exits with a nonzero status.
    This setting applies after training has started. It must be finite and positive.

    Default value: `60`

!!! example "s3_endpoint_url"
    The endpoint URL for an S3-compatible storage service, used for transferring payloads between clients and servers. It is used when payloads go over the network: with `clients.comm_simulation = false` or `server.disable_clients = true`.

!!! example "s3_bucket"
    The bucket for these payloads, such as `my-bucket` or `s3://my-bucket/folder`. It is required with `s3_endpoint_url`, and Plato creates it if it does not exist.

    Plato uses the login in `~/.aws/credentials`. You can set `access_key` and `secret_key` instead, but do not commit them.

!!! example "random_seed"
    The random seed for selecting clients. In cross-silo training, each edge server selects its clients with its own sequence from this seed. The samples that `data.testset_size` picks follow `data.random_seed`.

!!! example "ping_interval"
    The time interval in seconds at which the server pings the client.

    Default value: `25`

!!! example "ping_timeout"
    The time in seconds the server waits for a client to answer a ping before
    marking it disconnected. Client data loading, model loading, training and
    testing run off the socket event loop. FedAvg servers, including central
    and edge servers, evaluate the model in a worker thread so they can keep
    sending pings while the round waits for the result. Custom server hooks
    still run on the event loop and can delay pings.

    In simulation the default is 3600 seconds. With `disable_clients = true`,
    it is `payload_timeout + 30` seconds (150 seconds by default), so a ping
    reply can wait behind a model transfer. An explicit `ping_timeout` overrides
    either default.

!!! example "synchronous"
    Training is synchronous by default. Set `synchronous = false` under `[server]`
    for asynchronous training, as in `configs/EMNIST/fedavg_async_lenet5.toml`.

!!! example "detector_type"
    Only `examples/detector` reads this setting. Set `detector_type = "AsyncFilter"`
    or `"FLDetector"` to filter updates before aggregation.

!!! example "max_buffered_bytes"
    Limits the total size of buffered incoming reports and payloads. The default is
    the number of updates the server can hold times
    `max_payload_bytes + max_report_bytes`, and at least 1 GiB. This number is
    `clients.per_round`, or a silo's share of it on an edge server, or
    `algorithm.total_silos` on the central server of a cross-silo run. In the final
    personalization round, it is `clients.total_clients`.

    The server may need that much memory while updates wait for aggregation, and
    releases it after each round. Set this key to protect a small machine.
    An update that does not fit is refused, which stops a run with local workers.

!!! example "max_payload_bytes"
    Limits one incoming serialized payload across all its parts and chunks to
    `536870912` bytes (512 MiB) by default.

!!! example "periodic_interval"
    The time interval for a server operating in asynchronous mode to aggregate received updates. Any positive integer could be used for `periodic_interval`.

    Default value: `5` seconds

    !!! note "Note"
        This is only used when we are not simulating the wall-clock time using the `simulate_wall_time` setting below.

!!! example "simulate_wall_time"
    Whether or not the wall clock time on the server is simulated. This is useful when clients train in batches, rather than concurrently, due to limited resources (such as a limited amount of CUDA memory on the GPUs).

!!! example "staleness_bound"
    In asynchronous mode, whether or not we should wait for clients who are behind the current round (*stale*) by more than this value. Any positive integer could be used for `staleness_bound`.

    Default value: `0`

!!! example "minimum_clients_aggregated"
    When operating in asynchronous mode, the minimum number of clients that need to arrive before aggregation and processing by the server. Any positive integer could be used for `minimum_clients_aggregated`.

    Default value: `1`

!!! example "minimum_edges_aggregated"
    When operating in asynchronous cross-silo federated learning, the minimum number of edge servers that need to arrive before aggregation and processing by the central server. Any positive integer could be used for `minimum_edges_aggregated`.

    Default value: `algorithm.total_silos`

!!! example "do_test"
    Whether the server tests the global model and computes the global accuracy or perplexity.

    Default value: `true`. In cross-silo training, the default is `false` on the central server. Set `edge_do_test = true` to let each edge server test its model.

    The final round of the `fedavg_personalized` server does not change the global model.
    The server still tests and logs it, but `accuracy` in the results file is then the
    average of the personalized clients. It is `nan` if `clients.do_test` is `false`.

    In split learning, the server also tests after each client's turn with
    `do_test = false`, but it then ignores `trainer.target_accuracy`.

    !!! note "Structured evaluators"
        The optional [`[evaluation]`](evaluation.md) section runs after every model test, on the server and on each client that tests its model. For Lighteval metrics from the server, keep `server.do_test = true`. Set `clients.do_test = false` to evaluate only on the server.

!!! example "model_path"
    The path to the pretrained and trained models.

    Default value: `<base_path>/models/pretrained`, where `<base_path>` is specified in the `general` section.

    After a run, the final model is in this folder. The clients' last models are not kept. With `server.request_update = true`, clients also save their epochs there, and these files are deleted when the run ends.

!!! example "checkpoint_path"
    The path to temporary checkpoints used for resuming the training session.

    Default value: `<base_path>/checkpoints`, where `<base_path>` is specified in the `general` section.

    The server gives each fresh training run a random `Config.params["session_id"]`.
    It saves the ID in `session_id.txt` beside `current_round.pkl` and restores it
    with `--resume`. An older checkpoint without the file gets a new ID and one
    warning. The ID is a public run label, neither a secret nor an identity check.
    `Config.params["run_id"]` remains the local process ID.

    Each assignment carries the ID. Clients store it before loading data or
    building a trainer, and edge servers forward the central server's ID.
    Older clients ignore the field and newer clients use `None` when an older
    server omits it.

!!! example "diloco"
    The outer optimizer of `server.type = "diloco"`, in a `[server.diloco]`
    section. See [DiLoCo](<../examples/algorithms/1. Server Aggregation Algorithms.md#diloco>)
    for the other settings that a run needs.

    - `outer_optimizer` can be `nesterov` (default), `sgdm` (momentum) or
      `sgd`. All three follow `torch.optim.SGD`.
    - `outer_learning_rate` must be positive. Default value: `0.7`
    - `outer_momentum` must be at least 0 and below 1. `sgd` ignores it.
      Default value: `0.9`
    - `aggregation_weighting` can be `uniform` (default), which gives every
      client the same weight, or `num_samples`, the weights of FedAvg.
    - `apply_outer_optimizer_to` can be `parameters` (default) or
      `all_floating`. By default, buffers such as batch normalization
      statistics take the plain average. The second value also applies the
      outer optimizer to floating-point buffers.

!!! example "outbound_processors"
    A list of processors to apply on the payload before sending it out to the clients. Multiple processors are permitted.

    - `model_quantize_qsgd` Quantize model parameters with QSGD. The clients need the inbound processor `model_dequantize_qsgd`.
    - `unstructured_pruning` Set the 20% smallest weights in the payload to zero, over all its layers together. The share cannot be set in the configuration file. Omitted layers stay out of the payload. If the payload has no weights of `Conv2d` or `Linear` layers, nothing is pruned and a warning is logged. Follow with `model_compress` to reduce communication overhead.
    - `structured_pruning` Set the 20% smallest columns of each `Conv2d` and `Linear` weight in the payload to zero. The share cannot be set in the configuration file. Omitted layers stay out of the payload. If the payload has no weights of `Conv2d` or `Linear` layers, nothing is pruned and a warning is logged. Follow with `model_compress` to reduce communication overhead.
    - `model_compress` Compress model parameters with `Zstandard` compression algorithm. Must be placed as the last processor if applied.

!!! example "inbound_processors"
    A list of processors to apply on the payload right after receiving. Multiple processors are permitted.

    - `model_decompress` Decompress model parameters. Must be placed as the first processor if `model_compress` is applied on the client side.
    - `model_dequantize` Dequantize model parameters back to the 32-bit floating number format.
    - `model_dequantize_qsgd` Dequantize model parameters quantized with QSGD. The number of levels is read from the message.

!!! example "quantization_level"
    The number of levels if the server's `outbound_processors` lists `model_quantize_qsgd`. See `quantization_level` in the [`clients` section](clients.md) for the values.

    Default value: `64`

!!! example "downlink_bandwidth"
    The server's estimated downlink capacity (server to clients, or central server to edge servers in cross-silo training) in Mbps, shared by the clients of a round. It is used for computing the transmission time (see `compute_comm_time` in the `clients` section).

    Default value: `100`

!!! example "uplink_bandwidth"
    The server's estimated uplink capacity (clients to server, or edge servers to central server in cross-silo training) in Mbps, shared by the clients of a round. In asynchronous mode, `minimum_clients_aggregated` clients (or `minimum_edges_aggregated` edge servers) share it. It is used for computing the transmission time (see `compute_comm_time` in the `clients` section).

    Default value: `100`

!!! example "edge_downlink_bandwidth"
    The edge server's estimated downlink capacity (an edge server to its clients) in Mbps, used for computing the transmission time (see `compute_comm_time` in the `clients` section).

    Default value: same as `downlink_bandwidth`

!!! example "edge_uplink_bandwidth"
    The edge server's estimated uplink capacity (clients to their edge server) in Mbps, used for computing the transmission time (see `compute_comm_time` in the `clients` section).

    Default value: same as `uplink_bandwidth`

!!! example "request_update"
    In asynchronous mode with `simulate_wall_time = true`, ask clients that are further behind than `staleness_bound` for their current model instead of waiting for them to finish. In other runs, the server sends no such requests, but clients still save their model after every epoch, so leave this setting out.

    Default value: `false`

!!! example "network_to_sync"
    With `type = "fedavg_gan"`, the networks that the server sends to the clients: `both`, `generator`, `discriminator` or `none`.

    Default value: `both`

!!! example "payload_timeout"
    The time in seconds in which the transfer of one model must finish.

    Default value: `120`

!!! example "use_https"
    Whether clients connect to the server with HTTPS. Set it to `true` for devices that reach the server through an HTTPS proxy, as in the [deployment guide](../deployment.md).

    Default value: `false`
