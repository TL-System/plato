# Archived research examples

Follow a family name to its source at the
[`retired-sources-2026-12` tag](https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives).
The last active commit is the parent of the change that removed the code.
Where the archive captured the same source earlier, the revision in parentheses
identifies that snapshot. Use a separate checkout of the source revision to
read the original paths and runbooks. Historical commands may need older
dependencies, external checkpoints and datasets.

| Family and tagged source | What it did and why it was retired | Current alternative | Last active commit (snapshot) |
| --- | --- | --- | --- |
| <a id="nanochat"></a>[Nanochat][nanochat] | Text training used a separate tokenizer, model stack and CORE evaluator. Plato consolidated text fine-tuning on Transformers and PEFT. | [Qwen3 Federated LoRA](<case-studies/6. Qwen3 Federated LoRA.md>) uses different artifacts. | [`9ee92c52`][text] |
| <a id="lerobot"></a>[LeRobot / SmolVLA][lerobot] | Robotics policy training required conflicting dependencies and unpinned model and dataset revisions. | No maintained robotics replacement. | [`9ee92c52`][text] |
| <a id="legacy-vit"></a>[Legacy ViT factory][legacy-vit] | The DeepViT, T2T-ViT, SwinV2 and LeViT adapter relied on external code and could load weights even with `pretrained=false`. | Use installed Torchvision models where suitable. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="fedtp"></a>[FedTP][fedtp] | A server hypernetwork personalized attention. Both recipes depended on the retired ViT factory. | None. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="fedrlnas"></a>[FedRLNAS][fedrlnas] | Federated architecture search on MNIST duplicated a DARTS implementation that assumed CUDA and legacy tensor APIs. | None. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="pfedrlnas"></a>[pFedRLNAS / PerFedRLNAS][pfedrlnas] | Personalized architecture search tied MobileNetV3 to vendored NASViT internals and duplicated the CUDA-dependent DARTS code. | None. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="anycostfl-vit"></a>[AnyCostFL ViT][anycostfl-vit] | The local transformer was a separate model implementation. Maintenance focused on the variable-width ResNet. | AnyCostFL `example_ResNet.toml`. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="fedrolex-vit"></a>[FedRolex ViT][fedrolex-vit] | The rolling submodel experiment had its own transformer branch. Maintenance focused on ResNet. | FedRolex `example_ResNet.toml`. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="heterofl-mobilenetv3"></a>[HeteroFL MobileNetV3][heterofl-mobilenetv3] | This custom heterogeneous model lacked a dedicated training recipe. | HeteroFL `heterofl_resnet18_dynamic.toml`. | [`6311960c`][last-search] ([`477f2f1b`][search]) |
| <a id="fei"></a>[FEI][fei] | The RL experiment computed state correlations that disagreed with the published gradient definitions. | None. | [`e81248da`][last-fei] ([`3d4e08b2`][fei-source]) |
| <a id="rl-utils"></a>[Server-side RL utilities][rl-utils] (`rl` extra) | This old, separate interface used DDPG, SAC or TD3 to weight client updates on the server. It relied on a retired aggregation hook and did not train policies on clients. | For custom weights, use an [aggregation strategy](../references/servers.md#migrating-from-hook-overrides). For standalone RL, use [Gymnasium](https://gymnasium.farama.org/) environments with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/algos.html). | [`4e5d6ec4`][last-rl-utils] ([`ebbfaf60`][rl-snapshot]) |
| <a id="adahessian"></a>[AdaHessian unlearning][adahessian] | A single second-order retraining recipe required a separate optimizer dependency. | [Adam retraining](<algorithms/4. Federated Unlearning.md>) uses a different optimizer. | [`c1359992`][recipes] |
| <a id="modality-samplers"></a>[Modality-mask samplers][modality-samplers] | These samplers returned modality names where training loaders expect dataset indices. | Use a data partition sampler for indices. | [`c1359992`][recipes] |
| <a id="torch-hub"></a>[PyTorch Hub adapter][torch-hub] | The vision factory fetched unpinned model code over the network. | Use `model_type = "torchvision"` with the installed package. | [`c1359992`][recipes] |
| <a id="bert-shakespeare"></a>[BERT Shakespeare][bert-shakespeare] | The next-token recipe used bidirectional BERT, so earlier logits could depend on future tokens. | `fedavg_shakespeare_distilgpt2.toml`. | [`c1359992`][recipes] |
| <a id="older-split-llm-recipes"></a>[Llama 2 and OPT split learning][older-split-llm-recipes] | The WikiText-2 split recipes for Llama 2 7B and OPT 350M were consolidated around GPT-2. | `split_learning_wikitext2_gpt2.toml`. | [`c1359992`][recipes] |
| <a id="legacy-datalib"></a>[Multimodal dataset utilities][legacy-datalib] | No active datasource called the audio, video or annotation helpers. The REFER filters also returned incorrect IDs. | None. | [`6bb27818`][last-data] ([`fda60bec`][utilities]) |
| <a id="legacy-rl-env"></a>[Legacy Gym adapter][legacy-rl-env] | The unused environment returned the old four-value step result and could wait forever at the episode limit. | No direct Gymnasium replacement. | [`939d93cc`][last-gym] ([`fda60bec`][utilities]) |

The [model-search guide](<algorithms/10. Algorithms based on Neural Architecture Search and Model Search.md>)
covers the maintained ResNet variants. Generic Torchvision and Hugging Face
factories remain available. The Hugging Face factory serves causal language
models.

## Upstream source snapshots

The old checkout referenced upstream repositories as submodules. The tag also
preserves their source tarballs for [DViT][dvit-tar], [T2T-ViT][t2tvit-tar]
and [Nanochat][nanochat-tar]. See the [third-party notices][notices] for
license terms, attribution and revision information.

## Earlier examples

[Norm bounding][norm], [FjORD][fjord], [FL-MAML][fl-maml] and [CS-MAML][cs-maml]
are historical examples under `examples/outdated/`. They use older aggregation,
model or trainer interfaces. CS-MAML also imports its sibling FL-MAML code.
For new extensions, start with the [client guide](../references/clients.md).

[nanochat]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/nanochat/original
[lerobot]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/lerobot/original
[legacy-vit]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/legacy-vit/original
[fedtp]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fedtp/original/examples/model_search/fedtp
[fedrlnas]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fedrlnas/original/examples/model_search/fedrlnas
[pfedrlnas]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/pfedrlnas/original/examples/model_search/pfedrlnas
[anycostfl-vit]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/anycostfl-vit/original/examples/model_search/anycostfl
[fedrolex-vit]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fedrolex-vit/original/examples/model_search/fedrolex
[heterofl-mobilenetv3]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/heterofl-mobilenetv3/original/examples/model_search/heterofl/mobilenetv3.py
[fei]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fei/original/examples/reinforcement_learning/fei
[rl-utils]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/plato/utils/reinforcement_learning
[adahessian]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/adahessian/original/examples/unlearning/fedunlearning/fedunlearning_adahessian_MNIST_lenet5.toml
[modality-samplers]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/modality-samplers/original/plato/samplers
[torch-hub]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/torch-hub/original
[bert-shakespeare]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/bert-shakespeare/original/configs/HuggingFace/fedavg_shakespeare_bert.toml
[older-split-llm-recipes]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/older-split-llm-recipes/original/examples/split_learning/llm_split_learning
[legacy-datalib]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/legacy_datalib
[legacy-rl-env]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/legacy_rl_env
[dvit-tar]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/legacy-vit/dvit-upstream-1ccb152cea43fcbc3cd517a45c12c65734f8ace3.tar.gz
[t2tvit-tar]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/legacy-vit/t2tvit-upstream-0f63dc9558f4d192de926504dbddfa1b3f5db6ca.tar.gz
[nanochat-tar]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/nanochat/upstream-c75fe54aa7c1fa881701c246f9427bcbe4eee5a4.tar.gz
[notices]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/docs/third_party.md
[norm]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/norm_bounding
[fjord]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/model_search/fjord
[fl-maml]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/fl_maml
[cs-maml]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/cs_maml
[text]: https://github.com/TL-System/plato/commit/9ee92c52307cd3ecdce0c7416708c504bdb52137
[last-search]: https://github.com/TL-System/plato/commit/6311960cdd00955d4777e269ebee460be591065e
[search]: https://github.com/TL-System/plato/commit/477f2f1bb52a1b5a58c1f9f2d30f640039f83a8e
[last-fei]: https://github.com/TL-System/plato/commit/e81248dae1844fb5bc66a8d880c9a17b485606ac
[fei-source]: https://github.com/TL-System/plato/commit/3d4e08b26972e114d87ef39795e01f4dfa554b94
[last-rl-utils]: https://github.com/TL-System/plato/commit/4e5d6ec4484707ab317d326f9f344ef767cb5148
[rl-snapshot]: https://github.com/TL-System/plato/commit/ebbfaf6043ac1e165d6358a3cd4c79cd0884b190
[recipes]: https://github.com/TL-System/plato/commit/c1359992f70533c0f2a47d30742f9b14295da882
[last-data]: https://github.com/TL-System/plato/commit/6bb27818f8d7fface0277947ae47aca1dfd67196
[last-gym]: https://github.com/TL-System/plato/commit/939d93cc289c0fb12a1c4084a1bc3dd72df293a7
[utilities]: https://github.com/TL-System/plato/commit/fda60becedfa6236c11d415b87a868b52789a41e
