!!! example "base_path"
    The path prefix for datasets, models, checkpoints, and results. The settings `data_path`, `model_path`, `checkpoint_path` and `result_path` are relative to it. The command-line argument `-b` takes precedence.

    Default value: `./runtime`

!!! example "debug"
    In simulation, a worker crash stops the server with an error and a nonzero
    exit status. Set `debug = false` to allow surviving workers to retry
    unfinished logical clients when training in batches with
    `trainer.max_concurrency`. A failure that cannot be recovered still ends the run.

    Separately started devices follow the same disconnect policy for either
    value. The server keeps completed reports, drops unfinished work from the
    disconnected device and aggregates when the remaining participants finish.
    See [device wait settings](server.md) for an empty round.

    Valid values: `true` or `false`

    Default value: `true`
