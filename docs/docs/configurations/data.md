!!! example "datasource"
    The training and test datasets. The following options are available:

    - `HuggingFace`: including all datasets from Hugging Face (requires `dataset_name`)
    - `Torchvision`: including torchvision datasets such as MNIST, FashionMNIST, EMNIST, CIFAR10, CIFAR100, CelebA, or STL10 (requires `dataset_name`)
    - `LoRA`: a Hugging Face text dataset prepared for LoRA fine-tuning (requires `dataset_name`)
    - `CINIC10`
    - `FEMNIST`: Federated EMNIST
    - `TinyImageNet`
    - `Purchase`
    - `Texas`

    `MNIST`, `FashionMNIST`, `EMNIST`, `CIFAR10`, `CIFAR100`, `CelebA` and
    `STL10` are short names for `Torchvision` with that `dataset_name`.

!!! note "FEMNIST settings"
    Each client has its own data file. Set `reload_data = true`, so that a worker
    loads the right file when it takes over another client. Without it, the worker
    keeps training on the first client's images. Set `sampler = "all_inclusive"`,
    so that each client uses its whole file.

!!! note "FEMNIST evaluation"
    The packaged dataset has a training partition per client and one held-out
    test set at `test/0`. Set `clients.do_test = false` and `server.do_test = true`
    as in `configs/FEMNIST/FedAvg_LeNet.toml`. Plato rejects client-side testing
    at startup because clients have no test split. Only training images get
    random crops and rotations. The server reshapes and normalizes the held-out images.
    Use Plato 1.4.3 to reproduce older scores on augmented training data.

!!! example "Hugging Face text datasets"
    These settings apply to `HuggingFace` and `LoRA`:

    - `text_field`: the column with the text. Default value: `"text"`
    - `train_split` and `validation_split`: the names of the splits. Default
      values: `"train"` and `"validation"`
    - `dataset_config`: the configuration of a dataset that has several.
    - `dataset_revision`: a revision of the dataset, such as a commit SHA.
    - `[data.data_files]`: local files for each split, as in the
      [Qwen3 case study](<../examples/case-studies/6. Qwen3 Federated LoRA.md>).

    For `HuggingFace`, the default `preprocessing_mode = "corpus_lm"` joins the
    texts and cuts them into blocks of `block_size` tokens (default `128`, at most
    `1024`). `preprocessing_num_proc` is the number of processes that do this
    (default `4`).

    For `LoRA`, each text is cut off after `max_length` tokens (default `128`), and
    `shuffle_seed` (default `42`) sets the order of the texts.

!!! example "Hugging Face chat fine-tuning"
    Set `preprocessing_mode = "chat_sft"` to read conversations from
    `messages_field` (default `"messages"`). Plato caches the raw splits and
    tokenizes each conversation when a client or evaluator requests its row.
    Repeated reads tokenize the row again. `max_seq_length` keeps the most
    recent tokens and their matching labels. By default, it is the tokenizer's
    limit, but at most 1024.

    The default `label_strategy = "assistant_only"` masks user and system
    turns with `-100`. `"full_sequence"` trains on every token. To locate each assistant turn, Plato checks that the
    tokens before and through that turn match the start of the full conversation.
    A template may add one closing end-of-sequence token to each rendering.
    If it rewrites earlier turns, Plato names the tokenizer in an error and
    stops processing that batch.

    `pack_sequences = true` is not supported in this mode.

!!! tip "Torchvision configuration"
    When using the `Torchvision` datasource, specify `dataset_name` to choose the
    dataset class exposed by `torchvision.datasets`. Optional fields include:

    - `split_parameter`: name of the constructor argument controlling the split
      (defaults to `train` or `split` when available).
    - `train_split`, `test_split`, `unlabeled_split`: values passed to the split
      parameter for each subset. For boolean splits, strings such as `"train"`
      and `"test"` map to `True` and `False`.
    - `dataset_args` / `dataset_kwargs`: positional or keyword arguments shared
      across all splits.
    - `train_args` / `train_kwargs` (and the equivalents for `test` or
      `unlabeled`): per-split overrides.
    - `download`: whether to trigger dataset downloads (defaults to `true` when
      supported by the selected dataset).
    - For EMNIST, the balanced split is assumed by default; override
      `dataset_kwargs = { split = "<variant>" }` to select a different subset.
    - For CelebA, attributes and identities are enabled by default. To choose
      one of them, set `attr = true` or `identity = true` under
      `[data.celeba_targets]`. For other labels, such as
      `landmarks`, set `dataset_kwargs.target_type`. `celeba_img_size` is the image size (default `64`).

    !!! example "Sample Torchvision block"
        ```toml
        [data]
        datasource = "Torchvision"
        dataset_name = "MNIST"
        download = true

        train_kwargs = { train = true }
        test_kwargs = { train = false }
        ```

!!! example "data_path"
    Where the dataset is located, relative to the base path.

    Default value: `<base_path>/data`

    !!! note "Note"
        For `CINIC10`, set `data_path = "data/CINIC-10"` if the files are in that
        folder. For `TinyImageNet`, Plato also looks in the subfolder
        `tiny-imagenet-200`.

!!! example "download_url"
    Another address for the archive of `CINIC10` or `TinyImageNet`.

!!! example "sampler"
    How to divide the entire dataset to the clients. The following options are available:

    - `iid`
    - `noniid` Could have *concentration* attribute to specify the concentration parameter in the Dirichlet distribution

        !!! example "concentration"
            If the sampler is `noniid`, the concentration parameter for the Dirichlet distribution can be specified.

            Default value: `1`

    - `orthogonal` Each institution's clients have data of different classes. Could have *institution_class_ids* and *label_distribution* attributes. Each institution has the clients of one edge server, which are consecutive: with two silos and five clients, clients 1 to 3 belong to the first institution and clients 4 and 5 to the second.

        !!! example "institution_class_ids"
            If the sampler is `orthogonal`, the indices of classes of local data of each institution's clients can be specified. e.g., `0, 1; 2, 3` (the first institution's clients only have data of class #0 and #1; the second institution's clients only have data of class #2 and #3).

        !!! example "label_distribution"
            If the sampler is `orthogonal`, the class distribution of every client's local data can be specified. The value should be `iid` or `noniid`.

            Default value: `iid`

    - `mixed` Some data are iid, while others are non-iid. Must have *non_iid_clients* attributes

        !!! example "non_iid_clients"
            If the sampler is `mixed`, give the IDs of the clients whose datasets are non-i.i.d. as a string, such as `"1, 4"`. An integer `N` means clients 1 to `N`. Other clients' datasets are i.i.d.

    - `all_inclusive` Each client uses all samples of its data source, as for `FEMNIST`.

    - `label_quantity_noniid` Each client gets samples of `per_client_classes_size` classes, which is required, and `partition_size` is not used. Clients with the same class share its samples equally. See `configs/EMNIST/fedavg_lenet5_label_noniid.toml`.

    - `mixed_label_quantity_noniid` Like `label_quantity_noniid`, but some clients get the same classes. See `configs/EMNIST/fedavg_lenet5_mixed_label_noniid.toml`.

        !!! example "Required settings"
            - `per_client_classes_size`: the number of classes of each client.
            - `anchor_classes`: the list of classes that some clients have in common. It must have `per_client_classes_size` entries.
            - `keep_anchor_classes_size`: how many of these classes each of the other clients can get too.
            - `consistent_clients_size`: the number of clients with the anchor classes, chosen at random. To choose them yourself, set `consistent_clients` to a list instead. It counts from 0, so `[0, 1]` means clients 1 and 2.

    - `sample_quantity_noniid` The number of samples differs between clients, and `partition_size` is not used.

        !!! example "Settings"
            - `min_partition_size`: the smallest number of samples of a client. It is required.
            - `client_quantity_concentration`: a smaller value makes the clients' sizes differ more. Default value: `1.0`

    - `distribution_noniid` Both the number of samples and the label mix differ between clients, and `partition_size` is not used. See `configs/MNIST/mnist_distribution_noniid.toml`.

        !!! example "Settings"
            - `client_quantity_concentration`: a smaller value makes the clients' sizes differ more. Default value: `1.0`
            - `label_concentration`: a smaller value makes the clients' label mixes differ more. Default value: `1.0`
            - `min_partition_size`: the smallest number of samples of a client. Default value: `100`

!!! example "testset_sampler"
    How the test dataset is sampled when clients test locally. Any sampler type is valid.

    With `iid`, `noniid`, `mixed` and `orthogonal`, each client's test set has `partition_size` samples. Except with `iid`, which repeats samples if it needs more, `partition_size` must not be larger than the test dataset. With `orthogonal`, it must not be larger than the number of test samples in the client's classes.

    !!! note "Note"
        Without this parameter, the test dataset on either the client or the server is the entire test dataset of the datasource.

!!! example "random_seed"
    The seed for partitioning the dataset defaults to `1`. A client keeps the
    same samples when it moves to a different worker. Set a different seed to
    repeat an experiment with a different partition.

    `noniid`, `distribution_noniid`, `mixed`, and `orthogonal` pass the seed and
    client ID as separate inputs to NumPy's `SeedSequence`. This keeps both
    label weights and sample draws reproducible without shifting the same
    partitions to other clients when the seed increases by one.
    Independent draws can still overlap. To reproduce the previous sampling
    behavior, use Plato 1.4.3.

    Each round reads a client's samples in a new order. The order depends only on
    this seed, the client and the round, so repeated and resumed runs use the same
    orders. In split learning, each turn of a client has its own order. Private
    training (`trainer.type = "diff_privacy"`) draws random batches instead. Test
    samples keep one order.

!!! example "partition_size"
    The number of samples in each client's dataset.

!!! example "partition_distribution"
    Varies `partition_size` between clients with the samplers `noniid` and `mixed`. With `distribution = "uniform"`, `partition_size` is multiplied by a random number between `low` and `high`:

    ```toml
    [data.partition_distribution]
    distribution = "uniform"
    low = 0.4
    high = 1.0
    ```

    With `distribution = "normal"`, the random number has the mean `mean` and the standard deviation `high`. A size that is not positive or is larger than the dataset stops the run.

!!! example "testset_size"
    The number of samples in the server's test dataset when server-side evaluation is conducted.
