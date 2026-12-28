!!! note "Note"
    Your parameters in your configuration file must match the keywords in `__init__` of your model, optimizer, learning rate scheduler, or loss criterion. For example, if you want to set `base_lr` in the learning scheduler `CyclicLR`, you will need:

    ```toml
    [parameters]
    [parameters.learning_rate]
    base_lr = 0.01
    ```

!!! example "model"
    All the parameter settings that need to be passed as keyword parameters when initializing the model, such as `num_classes` or `cut_layer`. The set of parameters permitted or needed depends on the model.

    For classifiers that accept `num_classes`, set it under `[parameters.model]`
    to match the dataset. TinyImageNet needs 200 outputs and CIFAR-100 needs
    100. A value under `[data]` does not configure the model. A torchvision
    model with `pretrained = true` must keep its 1,000 ImageNet outputs.

!!! example "optimizer"
    All the parameter settings that need to be passed as keyword parameters when initializing the optimizer, such as `lr`, `momentum`, or `weight_decay`. The set of parameters permitted or needed depends on the optimizer.

!!! example "learning_rate"
    Use the scheduler's keyword arguments here. Durations such as `step_size`,
    `total_iters` and `T_max` count epochs. For `LambdaLR` and `MultiStepLR`,
    `milestone_steps` takes comma-separated epoch counts such as `"80ep,120ep"`
    or `"80, 120"`. At each milestone the rate is multiplied by `gamma`.
    `LambdaLR` also accepts a linear warmup, for example `warmup_steps = "3ep"`
    starts at zero and reaches the base rate after three epochs. Iteration
    suffixes such as `3it` are invalid. For timm's `multistep`, use a list
    such as `decay_milestones = [80, 120]` with the same completed-epoch
    convention. See
    [trainer settings](trainer.md) for scheduling across communication rounds.
    With `trainer.local_steps_per_round`, all durations count optimizer steps.
    Write them as plain numbers, such as `warmup_steps = 1000`.

!!! example "loss_criterion"
    All the parameter settings that need to be passed as keyword parameters when initializing the loss criterion, such as `size_average`. The set of parameters permitted or needed depends on the loss criterion.

!!! example "lora"
    The arguments of PEFT's `LoraConfig`, such as `r` and `lora_alpha`. The algorithm `fedavg_lora` requires this section.

!!! example "huggingface_token"
    An access token for gated Hugging Face models, set directly under `[parameters]`. Do not commit a configuration file that contains it.
