!!! example "type"
    Aggregation algorithm.

    The input should be:

    - `fedavg` the federated averaging algorithm
    - `fedavg_lora` federated averaging of LoRA adapters only. It requires [`[parameters.lora]`](parameters.md).
    - `fedavg_gan` federated averaging for Generative Adversarial Networks (GANs)
    - `mlx_fedavg` federated averaging for the [native MLX](../mlx.md) trainer
    - `split_learning` the Split Learning algorithm
    - `fedavg_personalized` the personalized federated learning algorithm
    - `pfedgraph` the Personalized Federated Learning with Inferred Collaboration Graphs algorithm

!!! example "cross_silo"
    Whether or not cross-silo training should be used.

    !!! example "total_silos"
        The total number of silos (edge servers). The input could be any positive integer.

    !!! example "local_rounds"
        The number of local aggregation rounds on edge servers before sending aggregated weights to the central server. The input could be any positive integer.

!!! example "fedavg_personalized"
    Set `algorithm.type = "fedavg_personalized"` for personalized FedAvg.

    !!! example "local_layer_names"
        Each entry must match a complete dot-separated component of at least
        one parameter name. For example, `["layer1"]` covers
        `layer1.0.conv1.weight` and the buffers under `layer1`. A misspelling
        stops the run before the client can upload a private layer.

        Clients omit these keys from every upload. The server retains its own
        values for them and sends a full starting model. A returning client
        restores its saved local layers over that model.

        If a private layer shares a tensor with another layer, that tensor
        stays private under both names. For example, `["wte"]` also covers
        `lm_head.weight` in GPT-2.

    !!! example "participating_client_ratio"
        The share of all clients, from 0 to 1, that the personalized server can
        select in regular rounds. In a simulation, these are the clients with the
        lowest numbers. It never keeps fewer than `clients.per_round`. In the
        final personalization round, it selects every client. Set this under
        `[algorithm.personalization]`.

        Default value: `1.0`

    !!! example "Settings of single methods"
        Set these under `[algorithm]`. The
        [chapter on personalized methods](<../examples/algorithms/8. Personalized Federated Learning Algorithms.md>)
        describes the methods.

        | Setting | Method | Meaning | Default |
        | --- | --- | --- | --- |
        | `adaptive_alpha` | APFL | Whether each client adjusts its mixing weight `alpha` once in every round. With `false`, `alpha` stays fixed. | `true` |
        | `personalization_epochs` | Ditto | The number of epochs that the personal model trains in each round. | `trainer.epochs` |
        | `local_epochs` | FedRep | In regular rounds, the number of epochs that train only the private layers. The remaining epochs of `trainer.epochs` train only the shared layers. | `1` |
        | `train_local_first` | LG-FedAvg | Whether each batch trains the private layers before the shared layers. With `false`, the shared layers are first. | `true` |

!!! example "data_transforms"
    The self-supervised examples require `[algorithm.data_transforms.train_transform]`.
    It selects how the training images are changed at random to form the views that the
    encoder compares.

    - `name` selects a transform from the Lightly library. Use `SimCLR`, `MoCoV1` or
      `VICReg`: they make the two views that the examples need. The shipped
      configurations use `SimCLR`. Plato also accepts `DINO`, `MAE`, `MSN`, `PIRL`,
      `VICRegL` and `FastSiam` for your own models. They make another number or kind of
      views, and SimCLR, BYOL and FedEMA stop with an error.
    - `[algorithm.data_transforms.train_transform.parameters]` holds the arguments of
      that transform. For `SimCLR`, `MoCoV1` and `VICReg`, set `input_size` to the
      image size, such as 32 for CIFAR-10. The default is 224. Plato sets the normalization
      for the dataset itself.

!!! example "pfedgraph"
    Configuration for pFedGraph.

    !!! example "pfedgraph_alpha"
        In this implementation, a larger `pfedgraph_alpha` weakens the effect
        of cosine similarity on the collaboration graph update.

        Default value: `0.8`

    !!! example "pfedgraph_lambda"
        Regularization strength for cosine similarity in the local objective.

        Default value: `0.01`

    !!! example "pfedgraph_similarity_metric"
        Similarity metric scope for graph inference. Use `all` for all parameters
        or `fc` to focus on the final fully-connected layers.

        Default value: `all`

    !!! example "pfedgraph_similarity_layers"
        Optional list of layer name substrings to use when computing model
        similarity for graph inference. Overrides `pfedgraph_similarity_metric`
        when provided.
