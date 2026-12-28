!!! example "type"
    The type of the client.

    - `simple` a basic client who sends weight updates to the server.
    - `split_learning` a client following the Split Learning algorithm. When this client is used, `clients.do_test` in configuration should be set as `False` because in split learning, we conduct the test on the server.
    - `fedavg_personalized` a client saves its local layers before sending the shared global model to the server after local training.
    - `self_supervised_learning` a client to prepare the datasource for personalized learning based on self-supervised learning.

!!! example "total_clients"
    The total number of logical clients. A separately started device owns its
    `-i` ID, an integer from 1 to `total_clients`. The newest connection for
    an ID takes over. A device that is still connected under that ID receives
    an explanation and exits with a nonzero status without reconnecting.
    The server also refuses out-of-range IDs.

!!! example "per_round"
    The number of clients selected per round, up to `total_clients`. With
    `server.disable_clients = true`, the first round waits for this many
    registered devices. Later rounds can use fewer after a disconnect.

    The final round of the `fedavg_personalized` server selects every client.

!!! example "do_test"
    Whether or not the clients compute test accuracies locally using local testsets. Computing test accuracies locally may be useful in certain cases, such as personalized federated learning.

    Valid values: `true` or `false`

    !!! note "Note"
        If this setting is `true` and `results.record_clients_accuracy = true`, test accuracies of every selected client in each round will be logged in a separate `.csv` file.

!!! example "test_interval"
    With `do_test = true`, test every specified number of rounds. By default
    clients test every round when testing is enabled. A skipped or disabled test
    reports `NaN` and cannot satisfy a target accuracy or perplexity. The final round
    of the `fedavg_personalized` server is always tested.

!!! example "enable_reconnect"
    Retry after a lost connection. A reconnected device announces its ID again.
    It can be selected in the following round or retry an empty round. A
    completed update from the old connection remains valid. Work still in
    progress and messages queued on the old connection are discarded.
    If a device loses the connection and does not reconnect, it exits with a
    nonzero status. Normal shutdown after training exits with status zero.

    Default value: `false`

!!! example "comm_simulation"
    In local simulation, exchange files through a shared checkpoint directory.
    With `server.disable_clients = true`, both peers always use the network,
    regardless of this setting.

    Default value: `true`

    !!! example "compute_comm_time"
        When client-server communication is simulated, whether or not the transmission time — the time it takes for the payload to be completely transmitted to the server — should be computed with a pre-specified server bandwidth.

!!! example "speed_simulation"
    Whether or not the training speed of the clients are simulated. Simulating the training speed of the clients is useful when simulating *client heterogeneity*, where asynchronous federated learning may outperform synchronous federated learning.

    Valid values: `true` or `false`

    If `speed_simulation` is `true`, we need to specify the probability distribution used for generating a sleep time (in seconds per epoch) for each client, using the following settings:

    !!! example "random_seed"
        This random seed is used exclusively for generating the sleep time (in seconds per epoch).

        Default value: `1`

    !!! example "max_sleep_time"
        This is used to specify the longest possible sleep time in seconds.

        Default value: `60`

    !!! example "simulation_distribution"
        Parameters for simulating client heterogeneity in training speed. It has an embedded parameter `distribution`, which can be set to `normal` for the normal distribution, `zipf` for the Zipf distribution (which is discrete), `pareto` for the Pareto distribution (which is continuous), or `uniform` for the uniform distribution.

        For the normal distribution, we can specify `mean` for its mean value and `sd` for its standard deviation; for the Zipf distribution, we can specify `s`; and for the Pareto distribution, we can specify `alpha` to adjust how heavy-tailed it is. `uniform` takes `low` (default `0`) and `high` (default `max_sleep_time`). Without this section, Plato uses `pareto` with `alpha = 1`. Here is an example:

        ```toml
        speed_simulation = true
        
        [clients.simulation_distribution]
        distribution = "pareto"
        alpha = 1
        ```

!!! example "sleep_simulation"
    Should clients really go to sleep (`false`), or should we just simulate the sleep times (`true`)?

    Default value: `false`

    Simulating the sleep times — rather than letting clients go to sleep and measure the actual local training times including the sleep times — will be helpful to increase the speed of running the experiments, and to improve reproducibility, since every time the experiments run, the average training time will remain the same, and specified using the `avg_training_time` setting below.

    !!! example "avg_training_time"
        The average training time in seconds **per epoch**. It is required with `sleep_simulation = true`. A client reports this time plus its sleep time, multiplied by `trainer.epochs`.

        When we are simulating the sleep times rather than letting clients go to sleep, we will not be able to use the measured wall-clock time for local training. As a result, we need to specify this value in lieu of the measured training time.

!!! example "outbound_processors"
    A list of processors for the client to apply on the payload before sending it out to the server. Multiple processors are permitted.

    - `model_deepcopy` Return a deepcopy of the state_dict to prevent changing internal parameters of the model within clients.
    - `model_quantize` Quantize model parameters.
    - `model_quantize_qsgd` Quantize model parameters with QSGD, to 4 or 8 bits per value. See `quantization_level` below. The server needs the inbound processor `model_dequantize_qsgd`.
    - `unstructured_pruning` Set the 20% smallest weights in the payload to zero, over all its layers together. The share cannot be set in the configuration file. Omitted layers stay out of the payload. If the payload has no weights of `Conv2d` or `Linear` layers, nothing is pruned and a warning is logged. Follow with `model_compress` to reduce communication overhead.
    - `structured_pruning` Set the 20% smallest columns of each `Conv2d` and `Linear` weight in the payload to zero. The share cannot be set in the configuration file. Omitted layers stay out of the payload. If the payload has no weights of `Conv2d` or `Linear` layers, nothing is pruned and a warning is logged. Follow with `model_compress` to reduce communication overhead.
    - `model_compress` Compress model parameters with `Zstandard` compression algorithm. Must be placed as the last processor if applied.
    - `model_encrypt` Encrypts model parameters using the public CKKS context at `.ckks_context/public`.

!!! example "inbound_processors"
    A list of processors for the client to apply on the payload before receiving it from the server.

    - `model_decompress` Decompress model parameters. Must be placed as the first processor if `model_compress` is applied on the server side.
    - `model_dequantize_qsgd` Dequantize model parameters if `model_quantize_qsgd` is applied on the server side.
    - `model_decrypt` Loads the shared client secret from `.ckks_context/client` and decrypts the incoming aggregate. Only clients can enable this processor. A missing key raises an error.

!!! example "quantization_level"
    The number of levels that `model_quantize_qsgd` rounds the size of a value to, from 2 to 128. Any other value stops the server at startup, and a device that you start yourself when it is first selected. Fewer levels give smaller uploads and larger rounding errors. With 8 levels or fewer, two values share one byte, about an eighth of the size of 32-bit values. With more levels, each value takes one byte.

    Tensors with fewer than two dimensions, such as biases and batch normalization statistics, are sent without quantization.

    Set the level in the section whose `outbound_processors` lists `model_quantize_qsgd`. The receiver reads it from the message.

    Default value: `64`
