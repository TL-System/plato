"""Diagnostics for explicitly retired backend configuration names."""

_ARCHIVE_INDEX = "https://platodocs.netlify.app/examples/archived/"


def raise_if_retired(name: str, *, category: str) -> None:
    """Reject a retired backend and point to its archived provenance."""
    backend = {
        "nanochat": "nanochat",
        "nanochat_core": "nanochat",
        "lerobot": "lerobot",
        "smolvla": "lerobot",
    }.get(name.lower())
    retired_categories = {
        ("model", "vit"): "legacy-vit",
        ("model", "torch_hub"): "torch-hub",
        ("optimizer", "adahessian"): "adahessian",
        ("sampler", "modality_iid"): "modality-samplers",
        ("sampler", "modality_quantity_noniid"): "modality-samplers",
        ("client", "mpc"): "mpc",
        ("server", "fedavg_mpc_additive"): "mpc",
        ("server", "fedavg_mpc_shamir"): "mpc",
        ("processor", "mpc_model_encrypt_additive"): "mpc",
        ("processor", "mpc_model_encrypt_shamir"): "mpc",
    }
    backend = retired_categories.get((category, name.lower()), backend)
    if backend is None:
        return
    message = f"The {category} '{name}' was retired."
    if backend == "nanochat":
        message += (
            " For supported text training, use "
            "configs/HuggingFace/fedavg_qwen3_06b_lora.toml."
        )
    if backend == "torch-hub":
        message += " Use model_type='torchvision' for installed torchvision models."
    raise ValueError(f"{message} See {_ARCHIVE_INDEX}#{backend}")


def raise_if_retired_config(filename: str) -> None:
    """Explain known historical recipe names when their files are missing."""
    from pathlib import Path

    archive = {
        "fedunlearning_adahessian_MNIST_lenet5.toml": "adahessian",
        "fedavg_resnet18_torchhub.toml": "torch-hub",
        "fedavg_shakespeare_bert.toml": "bert-shakespeare",
        "split_learning_wikitext2_llama2.toml": "older-split-llm-recipes",
        "split_learning_wikitext2_opt350m.toml": "older-split-llm-recipes",
        # FedAvg recipes
        "fedavg_wideresnet.toml": "cifar10-wideresnet",
        "test_enhance_resnet18.toml": "cifar10-test-enhance",
        "fedavg_alexnet.toml": "tinyimagenet-alexnet",
        "fedavg_googlenet.toml": "tinyimagenet-googlenet",
        "fedavg_inceptionv3.toml": "tinyimagenet-inceptionv3",
        "fedavg_squeezenet.toml": "tinyimagenet-squeezenet",
        "fedavg_general_mlp.toml": "purchase100-general",
        "fedavg_customized_multilayer.toml": "purchase100-custom",
        "fedavg_shakespeare_distilgpt2.toml": "shakespeare-distilgpt2",
        "fedavg_wikitext2_gpt2.toml": "wikitext2-gpt2",
        "fedavg_lenet5_mpc_additive.toml": "mpc",
        "fedavg_lenet5_mpc_shamir.toml": "mpc",
        # Self-supervised learning
        "mocov2_CIFAR10_resnet18.toml": "moco",
        "simsiam_CIFAR10_resnet18.toml": "simsiam",
        "swav_CIFAR10_resnet18.toml": "swav",
        "smog_CIFAR10_resnet18.toml": "smog",
        # Other examples
        "cs_maml_MNIST_lenet5.toml": "cs-maml",
        "fl_maml_MNIST_lenet5.toml": "fl-maml",
        "fjord_resnet18_dynamic.toml": "fjord",
        "norm_bounding_MNIST_lenet5.toml": "norm-bounding",
        "split_learning_wikitext2_gpt2.toml": "split-learning-gpt2",
        "split_learning_wikitext2_gpt2_attack.toml": "split-learning-gpt2",
        "split_learning_wikitext2_gpt2_lora.toml": "split-learning-gpt2",
        "subfedavg_MNIST_lenet5.toml": "sub-fedavg",
        "subcs_MNIST_lenet5.toml": "subcs",
        "attack_adaptive_MNIST_lenet5.toml": "attack-adaptive",
        "fedsaw_MNIST_lenet5.toml": "fedsaw",
    }.get(Path(filename).name)
    if archive is not None:
        raise ValueError(
            f"The configuration '{filename}' was retired. "
            f"See {_ARCHIVE_INDEX}#{archive}"
        )
