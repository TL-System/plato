Trainer settings are backend-specific. The optimizer, scheduler, and loss lists
below describe the PyTorch path unless stated otherwise. See
[Native MLX](../mlx.md) for the native LeNet-5/MNIST configuration and limits.

!!! example "type"
    The type of the trainer. The following types are available:

    - `basic` a basic trainer with a standard training loop.
    - `mlx` the native Apple Silicon trainer for the LeNet-5/MNIST reference.
    - `composable` the strategy-based trainer that exposes loss, optimiser, scheduler, data-loader, model-update, and testing strategies directly.
    - `timm_basic` a basic trainer with the [timm](https://timm.fast.ai/) learning rate scheduler.
    - `diff_privacy` a trainer that runs sample-level DP-SGD on each client.
      [Opacus](https://opacus.ai/api/privacy_engine.html) samples examples,
      clips each example's gradient and adds Gaussian noise to the aggregate.
      The protected unit is one training example. This gives neither local
      differential privacy for a client's message nor a client-level guarantee.
      See `configs/CIFAR10/fedavg_resnet18_dp.toml` for a ResNet-18 example.
      It needs Opacus: add `--extra dp` to both `uv sync` and `uv run`.
    - `HuggingFace` a trainer for Hugging Face causal language models and tokenizers.
    - `split_learning` a trainer that supports the split learning framework.
    - `self_supervised_learning` a trainer that supports personalized federated learning based on self supervised learning.
    - `gan` a trainer for Generative Adversarial Networks (GANs).
    - `fedprox` a trainer that adds the FedProx proximal term to the loss.
    - `pfedgraph` a trainer used by the pFedGraph personalized federated learning algorithm.

    !!! note "Framework shortcut"
        Plato also supports `framework = "mlx"`, which resolves to the MLX trainer backend.

    !!! example "max_physical_batch_size"
        The limit on the physical batch size when using the `diff_privacy` trainer.
        Splitting a logical batch to fit in memory still counts as one private
        optimizer step.

        Default value: `128`. The GPU memory usage of one process training the ResNet-18 model is around 2817 MB.

    !!! example "dp_epsilon"
        Target epsilon for the whole run at `dp_delta`. The trainer calibrates
        noise for a client training in every round, up to `rounds × epochs`
        epochs. With `algorithm.cross_silo = true`, a client can train in each
        edge aggregation round, for `rounds × algorithm.local_rounds × epochs`
        epochs in total. Calibration uses the logical batch count and Poisson
        sampling rate.
        A client that participates less often usually spends less.

        The logged epsilon is cumulative: it covers every round this client has
        trained in the run. Each client keeps its accounting in
        `<model_path>/private/<session ID>/diff_privacy/`, so the value stays
        right when the server assigns the client to another process or when you
        start the server with `--resume`. The epsilon is never sent. If you
        delete this folder, the log no longer includes the earlier rounds.
        Keep the original total round limit when resuming. Extra or repeated
        rounds can spend more than the target, and the log then shows it. If a
        training process is killed, for example because memory ran out, the
        logged epsilon does not include its steps of that round.

        Before calibrating noise, the private trainer keeps each dataset index
        once per client and logs how many repeated indices it drops. The client
        reports the number of records that are left as its sample count, which
        is its weight in the average. Use stable, disjoint partitions. If
        clients share a record, its use across clients needs separate
        accounting. The MNIST private example assigns 6,000
        distinct records to each of ten clients. Use Plato 1.4.3 to reproduce
        earlier results that calibrated noise for a single round.

        Default value: `10.0`

    !!! example "dp_delta"
        Delta used to calibrate noise and report epsilon for the run.

        Default value: `1e-5`

    !!! example "dp_max_grad_norm"
        The maximum norm of the per-sample gradients with the `diff_privacy` trainer. Any gradient with norm higher than this will be clipped to this value.

        Default value: `1.0`

!!! example "rounds"
    The maximum number of training rounds.

    `round` could be any positive integer.

!!! example "max_concurrency"
    The maximum number of clients (of each edge server in cross-silo training) running concurrently on each available GPU. If this is not defined, all clients of a round train at the same time. Set it when they do not fit in memory together.

    !!! note "Note"
        Plato will automatically use all available GPUs to maximize the concurrency of training, launching the same number of clients on every GPU. If `max_concurrency` is 7 and 3 GPUs are available, up to 21 clients train at the same time.

!!! example "target_accuracy"
    The target accuracy of the global model. The run ends after the first round that
    reaches it. Runs with a final personalization round ignore it in regular rounds.

!!! example "target_perplexity"
    The target perplexity of the global Natural Language Processing (NLP) model. It
    works like `target_accuracy`, but a lower value is better.

!!! example "epochs"
    The total number of epochs in local training in each communication round.
    With `local_steps_per_round`, this setting is not needed.

!!! example "local_steps_per_round"
    The exact number of optimizer steps that a client takes in each round. It
    replaces `epochs`: training stops in the middle of an epoch or goes through
    the data again as needed. With gradient accumulation, only updates count,
    not mini-batches.

    Each round reads the client's data in a new order. Without this setting,
    every round uses the same order.

    Learning-rate schedules then count optimizer steps instead of epochs. Give
    `warmup_steps`, `milestone_steps`, `T_max` and similar settings in steps.
    With `global_lr_scheduler = true`, round `r` begins at
    `(r - 1) × local_steps_per_round`.

    This setting requires the server type `fedavg`, `fedavg_lora` or `diloco`.
    It does not work with `clients.sleep_simulation` or the FedNova example.

!!! example "preserve_optimizer_state"
    Whether a client continues with the optimizer state of its last round, such
    as AdamW's averages and step count. The state stays on the client, in
    `<model_path>/private/<session ID>/optimizer/`. For AdamW, each file is
    about twice as large as the trained parameters. The learning rate still
    comes from the configuration and the schedule.

    This setting requires the same server types as `local_steps_per_round`. The
    trainers `diff_privacy`, `gan`, `mlx`, `self_supervised_learning` and
    `split_learning` refuse both settings. So do the Calibre and gradient leakage
    examples.

    Default value: `false`

!!! example "batch_size"
    The size of the mini-batch of data in each step (iteration) of the training loop.

!!! example "gradient_accumulation_steps"
    The number of mini-batches to accumulate before applying an optimizer step.

    It saves memory when training large models. Only the `HuggingFace` trainer and the FedDyn example use this setting. Other trainers ignore it.

    The `HuggingFace` trainer averages over all target tokens in the accumulated mini-batches. A step therefore has the same gradient as one large batch with the same rows, up to rounding and random layers such as dropout. If none of these mini-batches has a target token, the step changes no weights and its logged loss is `nan`.

!!! example "gradient_checkpointing"
    Whether activation checkpointing should be enabled when supported by the trainer/model stack.

    This is especially useful for Hugging Face LLM fine-tuning.

!!! example "optimizer"
    The type of the optimizer. The following options are supported:

    - `Adam`
    - `Adadelta`
    - `Adagrad`
    - `AdamW`
    - `SparseAdam`
    - `Adamax`
    - `ASGD`
    - `LBFGS`
    - `NAdam`
    - `RAdam`
    - `RMSprop`
    - `Rprop`
    - `SGD`

!!! example "lr_scheduler"
    Write schedules in **completed epochs**. The first epoch starts at position
    zero. All batches in an epoch use the same rate, including when the trainer
    accumulates gradients. A milestone of 30 changes the rate for epoch 31.
    The following PyTorch schedulers are supported:

    - `CosineAnnealingLR`
    - `LambdaLR`
    - `MultiStepLR`
    - `StepLR`
    - `ReduceLROnPlateau`
    - `ConstantLR`
    - `LinearLR`
    - `ExponentialLR`
    - `CyclicLR`
    - `CosineAnnealingWarmRestarts`

    To combine schedulers, list them after `ChainedScheduler`, which applies all
    of them in every epoch, or after `SequentialLR`, which applies one after the
    other. All of them read the same `[parameters.learning_rate]`. Only
    `CosineAnnealingLR` and `LambdaLR` ignore options that they do not know. The
    others stop with an error.

    For two epochs of linear warmup before cosine decay, set
    `lr_scheduler = "SequentialLR,LinearLR,CosineAnnealingLR"` and
    `lr_sequential_milestones = 2`. In `[parameters.learning_rate]`, set
    `start_factor = 0.5` and `total_iters = 2`. These options apply only to
    the warmup.

    For a [timm](https://timm.fast.ai/schedulers) epoch schedule, use
    `timm_basic`. This example warms up for three epochs and uses a cosine
    schedule. Plato rejects `sched_on_updates = true`.

    ```toml
    [trainer]
    type = "timm_basic"
    lr_scheduler = "timm"

    [parameters]

    [parameters.learning_rate]
    sched = "cosine"
    min_lr = 1.0e-6
    warmup_lr = 0.0001
    warmup_epochs = 3
    cooldown_epochs = 10
    ```

!!! example "loss_criterion"
    The default is `CrossEntropyLoss`. FedProx, pFedGraph, and FedDyn use
    this setting and `[parameters.loss_criterion]` for their task loss before
    adding their regularizers. An explicit `base_loss_fn` takes precedence.
    Use Plato 1.4.3 to reproduce runs that ignored the configured task loss.

    The following options are supported:

    - `L1Loss`
    - `MSELoss`
    - `BCELoss`
    - `BCEWithLogitsLoss`
    - `NLLLoss`
    - `PoissonNLLLoss`
    - `CrossEntropyLoss`
    - `HingeEmbeddingLoss`
    - `MarginRankingLoss`
    - `TripletMarginLoss`
    - `KLDivLoss`
    - `NegativeCosineSimilarity`
    - `NTXentLoss`
    - `BarlowTwinsLoss`
    - `DCLLoss`
    - `DCLWLoss`
    - `DINOLoss`
    - `PMSNCustomLoss`
    - `PMSNLoss`
    - `TiCoLoss`
    - `VICRegLoss`
    - `VICRegLLoss`
    - `MSNLoss`

    !!! note "Optional dependency"
        Install the `ssl` extra to use Lightly loss functions. For a symmetric
        loss, average `NegativeCosineSimilarity` over the two view assignments
        as in BYOL. Lightly 1.6 removed `SymNegCosineSimilarityLoss`.

        For `NTXentLoss`, set `parameters.loss_criterion.memory_bank_size` to
        `[capacity, projection_out_dim]` for a memory bank or `0` to disable it.

!!! example "global_lr_scheduler"
    By default, each round restarts the schedule at zero for `epochs` local
    epochs. Set `global_lr_scheduler = true` for a schedule spanning
    `rounds × epochs`. Round `r` begins at `(r - 1) × epochs`, even if the
    client skipped earlier rounds or the run resumed from a checkpoint.
    A personalization round after `rounds` starts its own schedule at epoch zero.
    The default cosine duration and the timm schedule use this full length.
    An explicit `T_max` sets the PyTorch cosine duration in epochs.
    With `local_steps_per_round`, read "epochs" here as "optimizer steps".
    In [split learning](<../examples/algorithms/7. Split Learning Algorithms.md>),
    a client's turn takes the place of a round.

    For example, to multiply the rate by 0.1 **after 80 rounds** of five
    epochs each, set the milestone to 400 epochs.

    ```toml
    [trainer]
    rounds = 100
    epochs = 5
    lr_scheduler = "MultiStepLR"
    global_lr_scheduler = true

    [parameters.learning_rate]
    milestone_steps = "400ep"
    gamma = 0.1
    ```

    `ReduceLROnPlateau` and timm's `plateau` use the last training loss of each
    epoch. They require a local schedule because a round number cannot recover
    the history of losses. Plato rejects these schedulers in global mode.
    Use Plato 1.4.3 to reproduce results from the earlier scheduling behavior.

!!! example "model_type"
    The repository where the machine learning model should be retrieved from. The following options are available:

    - `cnn_encoder` (for generating various encoders by extracting from CNN models such as ResNet models)
    - `general_multilayer` (for generating a multi-layer perceptron using a provided configuration)
    - `huggingface` (for [HuggingFace](https://huggingface.co/models) causal language models)
    - `torchvision` (for models from the installed [Torchvision model library](https://docs.pytorch.org/vision/stable/models.html))

    The name of the model should be specified below, in `model_name`.

    !!! note "Retired legacy ViT factory"
        The former `model_type = "vit"` factory and its `@`-encoded model names
        are archived. See [archived research examples](../examples/archived.md)
        for historical source and restoration. This retirement is specific to
        Plato's old factory; generic Hugging Face and Torchvision models are
        separate. The current `huggingface` factory serves causal language models
        and is not a replacement image-classification ViT factory.

!!! example "model_name"
    The name of the machine learning model. The following options are available:

    - `lenet5`
    - `resnet_x`
    - `vgg_x`
    - `dcgan`
    - `multilayer`

    For a CIFAR-10 FedAvg run, use `configs/CIFAR10/fedavg_resnet18.toml`.
    The former Wide ResNet example was removed because its model had no
    registered factory.

    !!! note "Note"
        If the `model_type` above specified a model repository, supply the name of the model, such as `gpt2`, `HuggingFaceTB/SmolLM2-135M`, or `Qwen/Qwen3-0.6B-Base`, here.

        For `resnet_x`, x = 18, 34, 50, 101, or 152; for `vgg_x`, x = 11, 13, 16, or 19.

!!! example "tokenizer_name"
    An optional tokenizer identifier to use instead of `trainer.model_name`.

    This is mainly useful for Hugging Face language-model workloads where the tokenizer/chat template comes from a separate repository.

!!! example "model_revision"
    The Hugging Face model revision passed to model configuration and weight
    loaders. Use an immutable commit SHA for reproducible runs. When omitted,
    existing configurations retain the default `main` revision. Plato disables
    automatic Hub kernel loading when it loads causal language models so a
    pinned run does not fetch additional kernel code.

!!! example "tokenizer_revision"
    The Hugging Face tokenizer revision. If omitted and the tokenizer repository
    matches `model_name`, it inherits `model_revision`. A different tokenizer
    repository defaults to `main`; set its own immutable revision explicitly.

!!! example "model_dtype"
    Hugging Face fine-tuning keeps trainable weights in `float32` so small
    optimizer updates survive rounding. For full fine-tuning, omit this key or
    set it to `"float32"`, even when the checkpoint uses lower precision.

    With `[parameters.lora]`, the frozen base can use `"float16"`,
    `"bfloat16"`, or `"float32"`. Omitting the key lets Transformers select
    the checkpoint dtype. If PEFT leaves a lower-precision base parameter
    trainable, for example an output head in `modules_to_save`, Plato logs a
    warning and promotes the whole model to `float32` to keep layer inputs and
    weights compatible.

    For LoRA with `gradient_accumulation_steps = 1` and a base model that ships
    16-bit weights, set `model_dtype = "float32"`. With OPT-125M in 16-bit, the
    adapter gradients were about 16% off.

!!! example "random_seed"
    Seeds model setup and local training for Hugging Face models. Other PyTorch
    trainers ignore it.

!!! example "model_seed / training_seed (MLX)"
    Optional seeds for native model construction and local training respectively.
    Training streams are scoped by logical client, round, and epoch. Omitted seeds
    retain legacy unseeded behavior. See [reproducibility controls](../mlx.md#reproducibility-and-training-controls).

!!! example "clip_grad_norm (MLX)"
    Optional global gradient norm limit for the default native training step.
    Must be finite and nonnegative; omitted means no clipping. Zero is valid.

Use the installed Torchvision factory in place of the retired
[PyTorch Hub adapter](../examples/archived.md#torch-hub). The current unlearning
recipe uses Adam for ordinary retraining. See the
[AdaHessian entry](../examples/archived.md#adahessian) for the earlier variant.
