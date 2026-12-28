# Archived research examples

Follow a family name to its source at the
[`retired-sources-2026-12` tag](https://github.com/TL-System/plato/tree/retired-sources-2026-12).
The last active commit is the parent of the change that removed the code.
A revision in parentheses identifies an earlier source snapshot. Use a
separate checkout of that revision to read the original paths and runbooks.
Historical commands may need older dependencies, external checkpoints and
datasets.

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
| <a id="moco"></a>[MoCoV2][moco] ([config][moco-config]) | A momentum encoder supplied a queue of negative examples. SimCLR covers the contrastive baseline without a separate queue. | [SimCLR](<algorithms/9. Personalized Federated Learning Algorithms based on Self-Supervised Learning.md#simclr>) | [`8c7044fc`][last-ssl] ([`ebbfaf60`][ssl-source]) |
| <a id="simsiam"></a>[SimSiam][simsiam] ([config][simsiam-config]) | A stop-gradient prediction loss aligned pairs of views. BYOL covers the same baseline comparison without negative pairs. | [BYOL](<algorithms/9. Personalized Federated Learning Algorithms based on Self-Supervised Learning.md#byol>) | [`8c7044fc`][last-ssl] |
| <a id="swav"></a>[SwAV][swav] ([config][swav-config]) | Clients predicted cluster assignments across views. Plato now uses Calibre for federated experiments with prototypes. | [Calibre](<algorithms/9. Personalized Federated Learning Algorithms based on Self-Supervised Learning.md#calibre>) | [`8c7044fc`][last-ssl] |
| <a id="smog"></a>[SMoG][smog] ([config][smog-config]) | This image baseline grouped representations in a memory bank. Its grouping logic added a separate training path without changing federated aggregation. | [Calibre](<algorithms/9. Personalized Federated Learning Algorithms based on Self-Supervised Learning.md#calibre>) | [`8c7044fc`][last-ssl] ([`ebbfaf60`][ssl-source]) |
| <a id="fei"></a>[FEI][fei] | The RL experiment computed state correlations that disagreed with the published gradient definitions. | None. | [`e81248da`][last-fei] ([`3d4e08b2`][fei-source]) |
| <a id="rl-utils"></a>[Server-side RL utilities][rl-utils] (`rl` extra) | This old, separate interface used DDPG, SAC or TD3 to weight client updates on the server. It relied on a retired aggregation hook and did not train policies on clients. | For custom weights, use an [aggregation strategy](../references/servers.md#migrating-from-hook-overrides). For standalone RL, use [Gymnasium](https://gymnasium.farama.org/) environments with [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/guide/algos.html). | [`4e5d6ec4`][last-rl-utils] ([`ebbfaf60`][rl-snapshot]) |
| <a id="adahessian"></a>[AdaHessian unlearning][adahessian] | A single second-order retraining recipe required a separate optimizer dependency. | [Adam retraining](<algorithms/4. Federated Unlearning.md>) uses a different optimizer. | [`c1359992`][recipes] |
| <a id="modality-samplers"></a>[Modality-mask samplers][modality-samplers] | These samplers returned modality names where training loaders expect dataset indices. | Use a data partition sampler for indices. | [`c1359992`][recipes] |
| <a id="torch-hub"></a>[PyTorch Hub adapter][torch-hub] | The vision factory fetched unpinned model code over the network. | Use `model_type = "torchvision"` with the installed package. | [`c1359992`][recipes] |
| <a id="bert-shakespeare"></a>[BERT Shakespeare][bert-shakespeare] | The next-token recipe used bidirectional BERT, so earlier logits could depend on future tokens. | [Qwen3 Federated LoRA](<case-studies/6. Qwen3 Federated LoRA.md>) uses local text. | [`c1359992`][recipes] |
| <a id="cifar10-wideresnet"></a>[CIFAR-10 Wide ResNet][cifar10-wideresnet] | This FedAvg run selected `wideresnet`, which had no registered factory. | `configs/CIFAR10/fedavg_resnet18.toml`. | [`c87563a4`][last-wide-resnet] |
| <a id="cifar10-test-enhance"></a>[CIFAR-10 ResNet-18 test settings][cifar10-test-enhance] | This copy of the FedAvg recipe changed only clients per round, concurrency and a debug setting. | `configs/CIFAR10/fedavg_resnet18.toml`. | [`4e5d6ec4`][last-configs] ([`ebbfaf60`][config-snapshot]) |
| <a id="tinyimagenet-alexnet"></a>[TinyImageNet AlexNet][tinyimagenet-alexnet] | This FedAvg recipe differed from the ShuffleNet run only in the choice of model. | `configs/TinyImageNet/fedavg_shufflenet.toml`. | [`4e5d6ec4`][last-configs] ([`ebbfaf60`][config-snapshot]) |
| <a id="tinyimagenet-googlenet"></a>[TinyImageNet GoogLeNet][tinyimagenet-googlenet] | The training loss expected a single tensor. GoogLeNet also returned auxiliary predictions. | `configs/TinyImageNet/fedavg_shufflenet.toml`. | [`4e5d6ec4`][last-configs] ([`ebbfaf60`][config-snapshot]) |
| <a id="tinyimagenet-inceptionv3"></a>[TinyImageNet Inception v3][tinyimagenet-inceptionv3] | Inception returned auxiliary predictions that the FedAvg training loss could not use. | `configs/TinyImageNet/fedavg_shufflenet.toml`. | [`4e5d6ec4`][last-configs] ([`ebbfaf60`][config-snapshot]) |
| <a id="tinyimagenet-squeezenet"></a>[TinyImageNet SqueezeNet][tinyimagenet-squeezenet] | This FedAvg recipe duplicated the ShuffleNet setup with a different model. | `configs/TinyImageNet/fedavg_shufflenet.toml`. | [`4e5d6ec4`][last-configs] ([`ebbfaf60`][config-snapshot]) |
| <a id="purchase100-general"></a>[Purchase100 general MLP][purchase100-general] | The `plato_multilayer` preset rebuilt the standard Purchase100 classifier. | `configs/Purchase100/fedavg_multilayer.toml`. | [`4e5d6ec4`][last-configs] |
| <a id="purchase100-custom"></a>[Purchase100 custom MLP][purchase100-custom] | This recipe specified the same hidden layers and activations as the standard classifier by hand. | `configs/Purchase100/fedavg_multilayer.toml`. | [`4e5d6ec4`][last-configs] |
| <a id="shakespeare-distilgpt2"></a>[Shakespeare DistilGPT-2][shakespeare-distilgpt2] | This language model used `tiny_shakespeare`, which required a dataset script the loader no longer runs. | [Qwen3 Federated LoRA](<case-studies/6. Qwen3 Federated LoRA.md>) uses local text. | [`4e5d6ec4`][last-configs] |
| <a id="wikitext2-gpt2"></a>[WikiText-2 GPT-2][wikitext2-gpt2] | The dataset loader rejected the unqualified `wikitext` name. Full GPT-2 updates also exceeded the socket message limit. | [SmolLM2 fine-tuning](<case-studies/4. Server-side Lighteval for SmolLM2.md>) uses a different dataset. | [`4e5d6ec4`][last-configs] |
| <a id="older-split-llm-recipes"></a>[Llama 2 and OPT split learning][older-split-llm-recipes] | These WikiText-2 recipes were consolidated into the [GPT-2 example](#split-learning-gpt2), now also archived. | [CIFAR-10 split learning](<algorithms/7. Split Learning Algorithms.md#split-learning>) for the protocol. | [`c1359992`][recipes] |
| <a id="legacy-datalib"></a>[Multimodal dataset utilities][legacy-datalib] | No active datasource called the audio, video or annotation helpers. The REFER filters also returned incorrect IDs. | None. | [`6bb27818`][last-data] ([`fda60bec`][utilities]) |
| <a id="legacy-rl-env"></a>[Legacy Gym adapter][legacy-rl-env] | The unused environment returned the old four-value step result and could wait forever at the episode limit. | No direct Gymnasium replacement. | [`939d93cc`][last-gym] ([`fda60bec`][utilities]) |
| <a id="model-randomized-response"></a>[Model randomized response][model-randomized-response] | `model_randomized_response` replaced each weight with a randomized 0 or 1. The privacy cost grew with the number of weights, so the configured epsilon did not cover the whole update. | No local privacy replacement. The [DP-SGD trainer](../configurations/trainer.md) protects individual training examples. | [`96a63446`][last-privacy-processors] |
| <a id="unary-encoding"></a>[Unary encoding][unary-encoding] | This helper converted weights to bits and randomized them independently. Only the retired model processor used it. | None. | [`96a63446`][last-privacy-processors] |
| <a id="feature-additive-noise"></a>[Feature noise][feature-additive-noise] | `feature_additive_noise` added noise without limiting how much one example could change the features. It passed labels through unchanged and reported privacy protection even with zero noise. | No replacement for local privacy of feature messages. | [`96a63446`][last-privacy-processors] |
| <a id="feature-processor"></a>[Feature processor base][feature-processor] | This class applied a function to feature and label pairs. Only the retired noise processor used it. | For custom processing, see [client payload strategies](../references/clients.md#strategy-extension-points). | [`96a63446`][last-privacy-processors] |
| <a id="mpc"></a>[Multi-party computation][mpc] (`mpc` extra, [additive][mpc-additive] and [Shamir][mpc-shamir] configs) | This client and server split updates into secret shares, but did not provide secure aggregation. Clients exchanged shares through one `round_info` file or S3 object that the server and every selected client could open. One share was enough to recover an update closely: additive sharing hid each tensor behind a single random offset, and the shipped Shamir recipe needed only one share. | None. Plato has no secure aggregation. [Homomorphic encryption](<algorithms/2. Secure Aggregation with Homomorphic Encryption.md>) protects updates in a different way: the server combines ciphertexts without the secret key, which all participating clients share. | [`67adfca2`][last-mpc] ([`ebbfaf60`][mpc-snapshot]) |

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

| Family and tagged source | What it did and why it was retired | Current alternative | Last active commit (snapshot) |
| --- | --- | --- | --- |
| <a id="cs-maml"></a>[CS-MAML][cs-maml] ([config][cs-maml-config]) | Its cross-silo meta-learning client depended on FL-MAML and the removed `edge.Report` interface. | [Tempo](<algorithms/11. Three-layer Federated Learning Algorithms.md#tempo>) for cross-silo training. | [`0e2fb30c`][last-examples] |
| <a id="fl-maml"></a>[FL-MAML][fl-maml] ([config][fl-maml-config]) | The meta-learning trainer could not accept the callbacks the client passes at startup. | [Per-FedAvg](<algorithms/8. Personalized Federated Learning Algorithms.md#per-fedavg>) for personalization. | [`0e2fb30c`][last-examples] |
| <a id="fjord"></a>[FjORD][fjord] ([config][fjord-config]) | This variable-width model used an undeclared `einops` dependency and the retired PyTorch Hub factory. | [HeteroFL](<algorithms/10. Algorithms based on Neural Architecture Search and Model Search.md#heterofl>) for variable-width ResNets. | [`0e2fb30c`][last-examples] |
| <a id="norm-bounding"></a>[Norm bounding][norm] ([config][norm-bounding-config]) | The server clipped client updates by norm but summed them without averaging. Its aggregation hook is obsolete. | The [custom aggregation guide](../references/servers.md#implementing-custom-strategies) shows coordinate-wise clipping with weighted averaging. | [`0e2fb30c`][last-examples] |
| <a id="server-strategies"></a>[Server strategies demo][server-strategies] | The script constructed servers and printed the selected strategies without starting training. | [Server quick start](../references/servers.md#quick-start). | [`0e2fb30c`][last-examples] |
| <a id="split-learning-gpt2"></a>[GPT-2 split learning][split-learning-gpt2] ([full][split-learning-gpt2-full], [LoRA][split-learning-gpt2-lora], [attack][split-learning-gpt2-attack]) | The full, LoRA and attack recipes used an unqualified WikiText dataset name. The data pipeline also interleaved tokens from different rows. | [CIFAR-10 split learning](<algorithms/7. Split Learning Algorithms.md#split-learning>) for the protocol. No direct split-LLM replacement. | [`0e2fb30c`][last-examples] ([`ebbfaf60`][examples-source]) |
| <a id="sub-fedavg"></a>[Sub-FedAvg][sub-fedavg] ([config][sub-fedavg-config]) | The personalized pruning example reset its mask each round and used ordinary FedAvg for aggregation. | [FedSCR](<algorithms/13. Model Pruning Algorithms.md#fedscr>) for pruning updates. | [`0e2fb30c`][last-examples] |
| <a id="subcs"></a>[SubCS][subcs] ([config][subcs-config]) | The three-layer version of Sub-FedAvg shared the same mask reset and used standard cross-silo averaging. | [Tempo](<algorithms/11. Three-layer Federated Learning Algorithms.md#tempo>) for three-layer training. | [`0e2fb30c`][last-examples] |
| <a id="attack-adaptive"></a>[Attack-adaptive aggregation][attack-adaptive] ([config][attack-adaptive-config]) | This learned aggregator used random attention weights unless the user provided a separately trained checkpoint. | [AsyncFilter](<algorithms/12. Poisoning Detection Algorithms.md#asyncfilter>) for asynchronous poisoning detection. | [`0e2fb30c`][last-examples] |
| <a id="fedsaw"></a>[FedSaw][fedsaw] ([config][fedsaw-config]) | This cross-silo example pruned client and edge updates. Plato consolidated its three-layer examples around Tempo. | [Tempo](<algorithms/11. Three-layer Federated Learning Algorithms.md#tempo>) for cross-silo training and [FedSCR](<algorithms/13. Model Pruning Algorithms.md#fedscr>) for pruning. | [`0e2fb30c`][last-examples] ([`ebbfaf60`][examples-source]) |

[nanochat]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/nanochat/original
[lerobot]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/lerobot/original
[legacy-vit]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/legacy-vit/original
[fedtp]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fedtp/original/examples/model_search/fedtp
[fedrlnas]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fedrlnas/original/examples/model_search/fedrlnas
[pfedrlnas]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/pfedrlnas/original/examples/model_search/pfedrlnas
[anycostfl-vit]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/anycostfl-vit/original/examples/model_search/anycostfl
[fedrolex-vit]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fedrolex-vit/original/examples/model_search/fedrolex
[heterofl-mobilenetv3]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/heterofl-mobilenetv3/original/examples/model_search/heterofl/mobilenetv3.py
[moco]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/ssl/moco
[moco-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/ssl/configs/mocov2_CIFAR10_resnet18.toml
[simsiam]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/ssl/simsiam
[simsiam-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/ssl/configs/simsiam_CIFAR10_resnet18.toml
[swav]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/ssl/swav
[swav-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/ssl/configs/swav_CIFAR10_resnet18.toml
[smog]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/ssl/smog
[smog-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/ssl/configs/smog_CIFAR10_resnet18.toml
[last-ssl]: https://github.com/TL-System/plato/commit/8c7044fc1aaff8b6e50f09f0257989ca48710bf7
[ssl-source]: https://github.com/TL-System/plato/commit/ebbfaf6043ac1e165d6358a3cd4c79cd0884b190
[fei]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/fei/original/examples/reinforcement_learning/fei
[rl-utils]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/plato/utils/reinforcement_learning
[adahessian]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/adahessian/original/examples/unlearning/fedunlearning/fedunlearning_adahessian_MNIST_lenet5.toml
[modality-samplers]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/modality-samplers/original/plato/samplers
[torch-hub]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/torch-hub/original
[bert-shakespeare]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/bert-shakespeare/original/configs/HuggingFace/fedavg_shakespeare_bert.toml
[cifar10-wideresnet]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/CIFAR10/fedavg_wideresnet.toml
[cifar10-test-enhance]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/CIFAR10/test_enhance_resnet18.toml
[tinyimagenet-alexnet]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/TinyImageNet/fedavg_alexnet.toml
[tinyimagenet-googlenet]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/TinyImageNet/fedavg_googlenet.toml
[tinyimagenet-inceptionv3]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/TinyImageNet/fedavg_inceptionv3.toml
[tinyimagenet-squeezenet]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/TinyImageNet/fedavg_squeezenet.toml
[purchase100-general]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/Purchase100/fedavg_general_mlp.toml
[purchase100-custom]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/Purchase100/fedavg_customized_multilayer.toml
[shakespeare-distilgpt2]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/HuggingFace/fedavg_shakespeare_distilgpt2.toml
[wikitext2-gpt2]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/HuggingFace/fedavg_wikitext2_gpt2.toml
[older-split-llm-recipes]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/retired/older-split-llm-recipes/original/examples/split_learning/llm_split_learning
[legacy-datalib]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/legacy_datalib
[legacy-rl-env]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/archives/legacy_rl_env
[model-randomized-response]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/plato/processors/model_randomized_response.py
[unary-encoding]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/plato/utils/unary_encoding.py
[feature-additive-noise]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/plato/processors/feature_additive_noise.py
[feature-processor]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/plato/processors/feature.py
[mpc]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/plato/mpc
[mpc-additive]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/MNIST/fedavg_lenet5_mpc_additive.toml
[mpc-shamir]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/configs/MNIST/fedavg_lenet5_mpc_shamir.toml
[dvit-tar]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/legacy-vit/dvit-upstream-1ccb152cea43fcbc3cd517a45c12c65734f8ace3.tar.gz
[t2tvit-tar]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/legacy-vit/t2tvit-upstream-0f63dc9558f4d192de926504dbddfa1b3f5db6ca.tar.gz
[nanochat-tar]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/archives/retired/nanochat/upstream-c75fe54aa7c1fa881701c246f9427bcbe4eee5a4.tar.gz
[notices]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/docs/third_party.md
[norm]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/norm_bounding
[fjord]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/model_search/fjord
[fl-maml]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/fl_maml
[cs-maml]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/outdated/cs_maml
[cs-maml-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/outdated/cs_maml/cs_maml_MNIST_lenet5.toml
[fl-maml-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/outdated/fl_maml/fl_maml_MNIST_lenet5.toml
[fjord-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/outdated/model_search/fjord/fjord_resnet18_dynamic.toml
[norm-bounding-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/outdated/norm_bounding/norm_bounding_MNIST_lenet5.toml
[server-strategies]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/basic/server_strategies.py
[split-learning-gpt2]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/split_learning/llm_split_learning
[split-learning-gpt2-full]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/split_learning/llm_split_learning/split_learning_wikitext2_gpt2.toml
[split-learning-gpt2-lora]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/split_learning/llm_split_learning/split_learning_wikitext2_gpt2_lora.toml
[split-learning-gpt2-attack]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/split_learning/llm_split_learning/split_learning_wikitext2_gpt2_attack.toml
[sub-fedavg]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/model_pruning/sub_fedavg
[sub-fedavg-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/model_pruning/sub_fedavg/subfedavg_MNIST_lenet5.toml
[subcs]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/model_pruning/sub_fedavg/subcs.py
[subcs-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/model_pruning/sub_fedavg/subcs_MNIST_lenet5.toml
[attack-adaptive]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/server_aggregation/attack_adaptive
[attack-adaptive-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/server_aggregation/attack_adaptive/attack_adaptive_MNIST_lenet5.toml
[fedsaw]: https://github.com/TL-System/plato/tree/retired-sources-2026-12/examples/three_layer_fl/fedsaw
[fedsaw-config]: https://github.com/TL-System/plato/blob/retired-sources-2026-12/examples/three_layer_fl/fedsaw/fedsaw_MNIST_lenet5.toml
[last-examples]: https://github.com/TL-System/plato/commit/0e2fb30cca0a44866e2b3e5dd5bfda16936b1817
[examples-source]: https://github.com/TL-System/plato/commit/ebbfaf6043ac1e165d6358a3cd4c79cd0884b190
[text]: https://github.com/TL-System/plato/commit/9ee92c52307cd3ecdce0c7416708c504bdb52137
[last-search]: https://github.com/TL-System/plato/commit/6311960cdd00955d4777e269ebee460be591065e
[search]: https://github.com/TL-System/plato/commit/477f2f1bb52a1b5a58c1f9f2d30f640039f83a8e
[last-fei]: https://github.com/TL-System/plato/commit/e81248dae1844fb5bc66a8d880c9a17b485606ac
[fei-source]: https://github.com/TL-System/plato/commit/3d4e08b26972e114d87ef39795e01f4dfa554b94
[last-rl-utils]: https://github.com/TL-System/plato/commit/4e5d6ec4484707ab317d326f9f344ef767cb5148
[rl-snapshot]: https://github.com/TL-System/plato/commit/ebbfaf6043ac1e165d6358a3cd4c79cd0884b190
[recipes]: https://github.com/TL-System/plato/commit/c1359992f70533c0f2a47d30742f9b14295da882
[last-wide-resnet]: https://github.com/TL-System/plato/commit/c87563a4d4dd8c9b36f90b3bb5414aa1198a3aec
[last-configs]: https://github.com/TL-System/plato/commit/4e5d6ec4484707ab317d326f9f344ef767cb5148
[config-snapshot]: https://github.com/TL-System/plato/commit/ebbfaf6043ac1e165d6358a3cd4c79cd0884b190
[last-data]: https://github.com/TL-System/plato/commit/6bb27818f8d7fface0277947ae47aca1dfd67196
[last-gym]: https://github.com/TL-System/plato/commit/939d93cc289c0fb12a1c4084a1bc3dd72df293a7
[utilities]: https://github.com/TL-System/plato/commit/fda60becedfa6236c11d415b87a868b52789a41e
[last-privacy-processors]: https://github.com/TL-System/plato/commit/96a634460b21cd4f14fe2abe9beaa66d193c16e9
[last-mpc]: https://github.com/TL-System/plato/commit/67adfca2fa90e575167311c42e73f8851616eda9
[mpc-snapshot]: https://github.com/TL-System/plato/commit/ebbfaf6043ac1e165d6358a3cd4c79cd0884b190
