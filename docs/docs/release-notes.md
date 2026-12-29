# Changes in 2.0.0

This page lists what changed in Plato 2.0.0 since the 1.4.3 release (tag
[`v1.4.3`](https://github.com/TL-System/plato/tree/v1.4.3)). Changes that affect
results come first.

!!! warning "Many results are different"
    We fixed these faults without a switch that brings back the old behavior.
    **To reproduce older numbers, use Plato 1.4.3.** That release has no lock
    file, so also install the package versions you used at the time. Do not mix
    accuracy from 1.4.3 and from 2.0.0 in one comparison.

## Changes since 2.0.0

These changes are in the `main` branch, but not in the 2.0.0 release.

- `fedavg_lenet5.toml` in `configs/MNIST/` and its `_dp`, `_timm` and
  `_timm_globalLR` variants send full updates, without pruning. `fedavg_lenet5.toml`
  trains for up to five rounds.
- Plato stops at startup if `clients.per_round` is larger than
  `clients.total_clients` or below 1.
- Plato warns at startup about a setting that looks misspelled.
- Several clients can start with an empty data folder: one downloads the Torchvision
  dataset and the others wait for it.
- Plato stops at startup if `outbound_processors` or `inbound_processors` is not a
  list, instead of ignoring the setting.
- An unknown name of a model, client, processor, server or other part stops the run
  with an error that names it.
- A run with Lighteval stops at startup if the server's model or tokenizer has no
  `save_pretrained()`, instead of scoring the untrained `trainer.model_name`.
- Lighteval can score LoRA models.
- Code that only served checkpoints, names and interfaces of older versions is gone.

## Results that change

The second column describes 1.4.3. Methods added after 1.4.3 are not listed.
Numbers compare the code just before and just after that one fix, in short runs
under the stated conditions. They are not the results that 1.4.3 gives.

### Data and testing

| Setting | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| EMNIST test set | The "test" images were the training images. | Tests use the held-out test images. ([#417]) | Every EMNIST accuracy |
| FEMNIST test set | Clients tested on the images they had trained on. The server's test images were cropped and rotated at random. | The server tests on the held-out images, without random changes. A config with `clients.do_test = true` stops at startup. ([#429], [#445]) | Every FEMNIST accuracy |
| Tiny ImageNet test set | After its own download, Plato did not find the files and stopped. With the official files unpacked by hand, it read the `test` folder, which has no labels, so all images counted as one class. Test images were also cropped at random. | The labeled validation images are used, with a fixed crop. ([#417]) | Every Tiny ImageNet accuracy. If you prepared your own `test` folder with one folder per class, only the crop changes. |
| `noniid`, `mixed`, `orthogonal` and `distribution_noniid` samplers | Clients could get the same samples. With `orthogonal` and equal class shares, all clients of a silo got exactly the same samples. With `random_seed = 0`, all `noniid` clients did. | Each client gets its own draw, which depends only on the seed and the client's number. Two clients can still share some samples by chance. ([#429]) | Every run with these samplers |
| `data.random_seed` not set | The seed was the process number, so data changed between runs and could change between rounds. | The seed is 1. ([#429]) | Configs without `data.random_seed` |
| Order of the training data | A client read its samples in the same order in every round. With MLX, every epoch also had the same order. In split learning, the order depended on which process trained the client. | Each round has a new order. In split learning, each turn has one, whichever process trains the client. With MLX, each epoch has one too. Each client keeps its samples, and the same seeds still give the same order. In MNIST runs with five seeds, this made no clear difference: accuracy after 20 rounds was 98.1% before and after the change. ([#516]) | Every run, except private training. The first round has a new order too, so runs of one round also change |
| `orthogonal` sampler in cross-silo training | Institutions took clients in turn, but each edge server has a block of consecutive clients. So an edge server also had clients with classes that it did not test on. | Clients have the classes of their own edge server. The global model can learn more slowly, because each silo now holds only its own classes. In MNIST runs with two silos and five clients (three seeds), the edge servers' mean accuracy on their own classes after three global rounds rose from 94.8% to 99.0% and from 78.1% to 96.3%. That of the global model on all classes fell from 89.2% to 87.9%. ([#517]) | Runs with this sampler and more clients than silos, also without `cross_silo` |
| Number of classes | Some configs built a model with too many outputs: 1,000 for Tiny ImageNet ShuffleNet and for CIFAR-10 in `fedavg_resnet18_torchhub.toml` (now `fedavg_resnet18_torchvision.toml`), 47 for FedAsync and FedProx on MNIST. CIFAR-100 ResNet-18 had 10 and stopped. | The outputs match the classes. ([#439], [#443]) | These configs |

### Training

| Setting | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| Learning-rate schedules | PyTorch schedules ignored `global_lr_scheduler` and started again in every round. `CosineAnnealingLR` and `LambdaLR` hardly changed the rate, because they counted in batches but moved once per epoch. timm schedules skipped a step after the first epoch, and the timm cosine schedule always ended after one round: in `fedavg_lenet5_timm_globalLR.toml`, the rate was 0.000001 from round 2 on, so training almost stopped. | With `global_lr_scheduler = true`, the schedule covers the whole run. The ResNet, Tiny ImageNet and FEMNIST configs that need it now set it. Without the setting, a schedule covers one round and then starts again. ([#429]) | Runs with a timm schedule, `CosineAnnealingLR` or `LambdaLR`, even with one round. With other PyTorch schedules, runs with `global_lr_scheduler = true` and the Tiny ImageNet ShuffleNet config, which now sets it. |
| Differential privacy | The noise was set for one round, so a run of many rounds spent more than `dp_epsilon`. | The noise covers every round a client can take part in. A repeated record is used once per client. Each client's weight in the average is its number of distinct records. The client logs the epsilon it has spent over the whole run. The ResNet models, which stopped with an error before, can train too. ([#429], [#430], [#489]) | Every run with private training over more than one round. More noise can lower accuracy. |
| Private EMNIST example | The config asked for `dp_epsilon = 10`, but the noise covered only one of its 100 rounds. | The noise covers the whole run. At 10, the example then does not learn, so the config uses `dp_epsilon = 60`. **This is a weak guarantee.** Accuracy after 100 rounds, mean of three seeds in a CPU simulation: 5.0% at 10, 39.1% at 60. ([#452]) | `configs/EMNIST/fedavg_lenet5_dp.toml` |
| FedProx | The penalty was the distance, not its square. It was measured from the random weights that the client started with, not from the model it had just received. The shipped MNIST config named an optimizer that does not exist. | The squared distance to the received model is used. The config selects `trainer.type = "fedprox"`. ([#417], [#429]) | Every FedProx run |
| FedMoS | Two gradients cancelled each other, so `algorithm.a` had no effect. | Both gradients use the current batch. The MNIST example uses `a = 0.9`, because training with `a = 0.1` diverged. ([#429]) | Every FedMoS run |
| SCAFFOLD | With `max_concurrency`, as in the shipped config, the corrections were lost and SCAFFOLD ran as plain FedAvg. Without it, the correction had the wrong sign and could come from another client. | The corrections reach the server and follow the paper. Each client keeps its own. ([#417]) | Every SCAFFOLD run |
| FedDyn | The client's penalty was measured from the random weights that the client started with, and part of it was counted twice. The history of earlier rounds was saved, in one file for all clients, but never used. The server used plain averaging. | The penalty is measured from the model that the client received, and the server keeps the history that FedDyn needs. It requires plain SGD and a synchronous server. ([#417]) | Every FedDyn run |
| MOON, FedEMA | A client could use another client's earlier model. | Each client uses only its own. ([#432]) | Runs where one worker trains several clients, the usual case in a simulation |
| Split learning | Clients trained on no samples, so their layers never changed. The server's trained layers were overwritten at the end of a client's turn, and the model was not tested. Every batch started with a new optimizer and a new schedule, so momentum had no effect and the learning rate did not follow its schedule. | Both parts train, and the complete model is tested. In three short CIFAR-10 runs with two clients and two turns each, accuracy went from 9.8–12.5% to 19.6–22.3%. Momentum works on both sides within a client's turn. Schedules count epochs, within a turn or, with `global_lr_scheduler`, across the run. The CIFAR-10 config uses a learning rate of 0.01 instead of 0.1: after 20 turns, accuracy was 51.7% instead of 47.8% (three seeds). ([#426], [#453], [#496], [#505]) | Every split learning run |
| LoRA fine-tuning | Every text was filled up to `max_length` on the left, so the first real token was learned and scored from padding. Models with "llama" in their name always got the original Llama tokenizer. | Texts are filled only to the longest one in the batch, on the right. Each model gets its own tokenizer. Rows with fewer than two tokens are dropped. ([#431]) | Every LoRA run and its perplexity |
| `gradient_accumulation_steps` above 1 | Each small batch had the same weight in a step, whatever its number of target tokens. If fewer batches were left for the last step, their gradient was too small. With a 16-bit base model, which Transformers 5 loads for OPT, small gradients also lost digits. | Every target token has the same weight, and gradients are more precise. In the shipped OPT-125M config, perplexity went from about 39.5 to 38.2 (three seeds). Almost all of this gain comes from precision: with a 32-bit base model, the result hardly changed (one seed). ([#418], [#476]) | Runs with the Hugging Face trainer and this setting, including `fedavg_opt_lora.toml` |
| Perplexity | The first token of each text was counted, although nothing predicts it. | Only predicted tokens are counted. ([#431]) | Every perplexity from the Hugging Face trainer |
| `--resume` | It trained one more round after a run that had finished or had reached its target, and two more after a personalized run. | A run that has finished or reached its target stops with a message. A resumed personalized run gets exactly one personalization round. ([#468], [#493]) | Runs resumed after their last regular round, or after they reached `trainer.target_accuracy` or `trainer.target_perplexity` |
| Full Hugging Face fine-tuning | With Transformers 5, a model trained in the precision of its checkpoint. In bfloat16, most small updates were rounded away. | Trained weights are always float32. This needs more memory and doubles an upload compared with bfloat16. ([#435]) | Full fine-tuning with Transformers 5 from a low-precision checkpoint |

### Aggregation and client selection

| Method | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| FedSCR | The server used the average of the clients' weight changes as if it were the complete model. | The changes are added to the server's model. ([#426]) | Every FedSCR run. These results are not a FedAvg baseline. |
| FedAsync | Started with `fedasync.py`, it ran as plain FedAvg. Started with `fedasync_strategy.py`, it used only the first report when the server found several at once, and dropped the others without a message. | Both use FedAsync's own aggregation. It mixes in every report, one after another, each with its own staleness. In MNIST runs with 5 clients per round (three seeds), using every report raised accuracy after 10 rounds from 30.7% to 54.0%. ([14ce22af], [#426], [#515]) | Every run with `fedasync.py`. With `fedasync_strategy.py`, runs in which several reports arrived together, as in the CIFAR-10 config |
| Port | Its own aggregation was never called, and the run stopped with an error. | It runs its own aggregation. ([14ce22af], [#426]) | Every Port run |
| Polaris, Calibre | Their own server code for updates was skipped. Calibre's server averaged updates as in plain FedAvg. Polaris averages like FedAvg, but its client selection never saw how large the updates were. | It is used. Calibre now averages updates weighted by samples and divergence. ([#408], [#485]) | Every run of these methods |
| FedBuff | A late update was measured against the current model, which cancelled the progress made since the client started. | It is measured against the model that the client received. In one asynchronous MNIST run with one seed and four rounds, accuracy went from 18.6% to 26.4%. ([#444]) | Runs with late updates |
| `server.request_update = true` | When the server asked a late client for its model, the client could not load it, and the run did not continue. | The client sends the model it had at the requested time, or the one after its first epoch. ([#466], [#472]) | Runs in which the server asks a late client. Such a run had no results past that point. The FedBuff and Port configs for CIFAR-10 turn this setting on. |
| `model_quantize` on the clients, without `model_dequantize` on the server | Together with `model_compress`, the server added the updates in 16 bits, which rounded away the small shares of many clients. In the detector example, AsyncFilter then stopped with an error, and the Min-Sum and Gaussian attacks were less exact. Alone, `model_quantize` stopped the run. So did a list with only a pruning processor. | These lists work. The server and the detector example compute in 32 bits. In MNIST runs with 100 clients per round (one seed), adding in 16 bits gave 88.3%, and `model_dequantize` on the server gave 93.0%. ([#491], [#500], [#511]) | Runs with these processors and many clients per round, or with the detector example. No shipped config is affected. |
| Models with one tensor for the input embedding and the output layer, such as GPT-2 | The tensor was sent twice, and methods that compare whole updates counted it twice. | It is sent and counted once. A GPT-2 update shrinks from 622 to 475 MiB. FedAvg gives the same results. ([#465]) | Knot, FedAdp, Tempo and the detector example with such models |
| Asynchronous examples | The AsyncFilter configs for CIFAR-10 and CINIC-10 and the EMNIST config ran synchronously. The CIFAR-10 config also had no filter. | They run asynchronously, and the filter is on. ([#439]) | These configs |
| AFL | The server chose clients by their mean loss. With `max_concurrency`, the loss before training was lost and a training loss took its place. | It uses the sum of the losses over the client's samples, measured before training. ([#433]) | Every AFL run |
| Average client accuracy | A client that did not test counted as 0%. | It is left out. If no client tested, accuracy is `nan`. ([#444]) | Runs with `clients.do_test = true` where some clients skip tests. For runs without any test, see [Accuracy without tests](#what-you-may-have-to-change). |
| `server.random_seed` in cross-silo training | Edge servers did not use it, so two equal runs selected different clients. | Each edge server has its own sequence from this seed. Equal synchronous runs select the same clients, also after `--resume`. ([#519]) | Cross-silo runs that set `server.random_seed` and select only some of a silo's clients |

### Attacks and defenses

| Setting | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| History of the detector example | A second run in the same directory continued from the first run's history. This always happened with AFA, and with AsyncFilter and FLDetector when the server got the same process ID again, which is common in containers. After `--resume`, AFA could count one round twice. AsyncFilter stopped with an error when an update was 20 or more rounds late. | Each run starts with an empty history, and AFA counts each round once. AsyncFilter accepts updates of any age. ([#479], [#494]) | Repeated runs in the same directory, above all with AFA, resumed AFA runs, and AsyncFilter with a large `staleness_bound` |
| `Fang` attack in the detector example | It stopped with an error. | It follows its paper: the attacker knows the updates of all clients. With *c* attackers, it needs more than 2*c* + 2 updates in a round. In one MNIST run with Krum and 2 attackers among 10 clients, accuracy after 8 rounds was 8.5%, against 69.1% without the attack. ([#501]) | Every run with `Fang` |
| Oblivion attacks in the detector example | All three stopped with an error. | They run, but need an importance map that Plato does not provide. [Chapter 12](<examples/algorithms/12. Poisoning Detection Algorithms.md>) lists how they differ from the paper. ([#482], [#502]) | Every run with these attacks |
| Defenses in the gradient leakage example | **`Outpost` had no effect.** It computed the protected gradients, but the attack and the training used the original ones. Without `algorithm.noise_random_seed`, the run stopped with an error. `GradDefense` stopped with an error: in every run with `clip = true`, which the configs set, and on a GPU without it. | `Outpost` protects the gradients again and does not need the seed. `GradDefense` runs with both settings, also on a GPU. In one attack on an MNIST image with LeNet, the quality of the attacker's reconstruction (PSNR; lower means better protection) was 25.3 dB without a defense, 23.9 dB with the old `Outpost` and 16.5 dB now. ([#508]) | **Every result with `Outpost` from code since 18 September 2024. It shows no defense, so repeat the experiment.** |

### Unlearning

| Method | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| Knot | Every client received the best cluster's model, so a cluster could start again from a model trained on deleted data. | A client receives its own cluster's model. **Accuracy early in training is lower.** In one seeded pair of seven-round MNIST runs it went from 34.2% to 22.0% with optimized clusters, and from 42.4% to 29.2% with random clusters. ([#426]) | Every Knot run |
| Knot after a deletion | Clients trained on a new random part of the dataset, not on their own samples. | A client keeps its own samples, minus the deleted ones. ([#446]) | Knot runs, from the deletion round on |
| FedUnlearning after a deletion | Repeated samples were removed one copy at a time, so most "deleted" samples stayed. | Every copy is removed. In the MNIST example, 1,800 of a client's 6,000 distinct samples go, where 123 went before. ([#446]) | FedUnlearning runs, from the deletion round on |
| Both | A client that first trained after the deletion round still used the data it had asked to delete. | It leaves that data out. FedUnlearning records `nan` as the accuracy of the deletion round, because the restored model has not been tested yet. ([#446], [#454]) | Runs with a deletion |

### Personalized methods

| Method | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| Ditto, APFL | All clients shared one saved personal model, and a new personal model started from random weights. | Each client has its own. It starts from the global model that the client receives when it first takes part. This start alone raised the final accuracy in short MNIST runs (20 clients, mean of three seeds) from 50.0% to 68.3% for Ditto and from 61.2% to 68.7% for APFL. ([#417], [#504]) | Every Ditto and APFL run |
| Methods with private state, SCAFFOLD, FedSCR, MaskCrypt | A new run in the folder of an earlier run loaded that run's private state, such as personal models and Hermes masks. FedSCR did so only if the earlier server was killed. MaskCrypt did so for clients first selected in round 3 or later. | A new run starts without it, also on a device that kept running after the earlier run. ([#462], [#470], [#475]) | Repeated runs in the same folder |
| Ditto | The personal model trained with plain SGD at a rate of 0.01 and cross entropy. `[parameters.optimizer]` was ignored. | It uses the configured optimizer and loss. ([#460]) | Every config with other values, including the shipped one |
| APFL | The reported accuracy was that of the shared model. | It is that of the client's own mixture. ([#460]) | Every reported APFL accuracy |
| Per-FedAvg | The temporary first step changed the optimizer's momentum. | It no longer does. ([#460]) | Runs with momentum |
| FedPer, FedRep, LG-FedAvg | The server averaged the layers that should be private, and new clients started from that average. | New clients start from the server's initial values for these layers. ([#456]) | FedPer; sometimes FedRep and LG-FedAvg. FedBABU gave the same results. |
| Clients in the final personalization round | Only `per_round` clients were personalized, 2 of 10 in the shipped configs. With most methods, the saved final model was an average of their personalized models. | Every client is personalized, and the reported accuracy is the average over all of them, also with `server.do_test = true`. It is `nan` if `clients.do_test = false`. The final model is the global model of the last regular round. An asynchronous run first waits for clients that are still busy, and drops late updates from regular rounds. Regular rounds are the same as before. The round takes longer and needs more server memory. ([#484], [#488], [#509]) | Every method with a personalization round, including SimCLR, BYOL, FedEMA and Calibre |
| Hermes | Clients never received their personalized models, and the pruning masks were ignored when models were averaged. The check of how much was already pruned always returned zero. | Each client receives its own model, and the masks decide which weights are shared. The check finds the saved mask. ([#426]) | Every Hermes run |

### Self-supervised examples

| Setting | What was wrong | What happens now | Who is affected |
| --- | --- | --- | --- |
| Accuracy after personalization | With `max_concurrency`, the value was a nearest-neighbor score, not the accuracy of the client's classifier. | It is the accuracy of the trained classifier. ([#455]) | SimCLR, BYOL, FedEMA |
| Final personalization round | Calibre also trained its encoder on the client's labels, with the epochs and batch size of the regular rounds. In FedEMA, a returning client first mixed its own last model into the encoder. In all four examples, the encoder's batch normalization statistics changed. | Each client trains only its classifier, on the fixed encoder of the last regular round, with the epochs and batch size in `ssl_personalization.toml`. The final checkpoint holds that encoder. Mean accuracy on one briefly trained model each (two clients, three seeds): Calibre from 41.4% to 37.3% with both of its fixes, FedEMA from 30.6% to 34.7%. ([#417], [#469], [#471], [#474]) | SimCLR, BYOL, FedEMA, Calibre: accuracy after personalization, and the final checkpoint. In older runs, `checkpoint_<model>_<rounds>.safetensors` holds the encoder of the last regular round. |
| FedEMA's blending scale (`adaptive_divergence_scale = true`) | The server measured it only in the first rounds, up to `compute_scale_before_round`. A client that first trained later always started from the plain global model. A client that returned within these rounds was measured again. | Each client is measured once, after the first round in which it trains, as in the paper. ([#490], [#497]) | FedEMA runs with more than two rounds. The shipped config has two. |
| Calibre on an Apple GPU (`-m`) | The final round stopped with an error. | It finishes. ([#473]) | Calibre with `-m` |
| Accuracy in regular rounds | Each test image was compared with only as many training images as the client had test images (1,024 in the shipped configs, of 50,000). They were unrelated to the client's data, and cropped and flipped at random. | It is compared with all training images, without random changes, so one model always gets the same score. For one client of one saved Calibre model, using all training images raised the score from 20.5% to 33.7%. ([#417], [#461], [#463]) | SimCLR, BYOL, FedEMA, Calibre |

## Privacy fixes

In these cases, the server could read more than the method allows. This matters if
you ran 1.4.3 with real clients.

- **FedPer, FedRep, FedBABU and LG-FedAvg** sent their private layers with every
  upload. They now stay on the client. A layer name in
  `algorithm.local_layer_names` that matches nothing stops the run. These methods
  cannot be combined with homomorphic encryption. A private layer that shares its tensor
  with another layer stays private under both names. ([#456], [#465])
- **Ditto** sent each client's personal model to the server in the final round. It
  now stays on the client. ([#460])
- **Pruning** put private layers back into the upload. This affected only configs
  that combined a pruning processor with a method above. ([#457])
- **Homomorphic encryption:** the server had the secret key and could decrypt the
  model. It now has only the public key. ([#426])
- **Multi-party computation** did not hide updates. Clients exchanged their shares through
  one file or S3 object that the server and every selected client could open, and one
  share was enough to recover an update closely. It is
  [removed](examples/archived.md#mpc). ([#459])

With private training, the real privacy loss in 1.4.3 could be higher than
`dp_epsilon`. See the row on differential privacy [above](#training).

## What you may have to change

- **Python and uv.** Python 3.14 is the default, and 3.13 still works. The lock file
  needs uv 0.14.0 or newer. ([#425]) See [Installation](install.md).
- **Extras.** Self-supervised examples need `--extra ssl`. The `mpc` and `rl` extras
  are gone.
- **Same version everywhere.** Run the server and all clients from the same version of
  Plato. The messages between them have changed. A 1.4.3 server does not register a
  2.0.0 client, and the client waits without an error message. ([#427])
- **Your own server class.** A FedAvg server that defines `aggregate_weights` or
  `aggregate_deltas` now stops at startup. Before, Plato could ignore that code. Move
  it to an [aggregation strategy](references/servers.md#custom-aggregation).
  Read a round's updates from `self.updates` in `weights_received()`, because the server
  frees them after the round. In `select_clients()`, `context.updates` is empty. Use
  `on_reports_received()` instead. ([#426], [#464])
- **Your own algorithm for FedAsync.** `FedAsyncAggregationStrategy` now calls your
  `aggregate_weights` once for each report, with a list of one model. Before, it passed
  all models in one call. ([#515])
- **Your own samplers.** To get a new order in each round, `get()` must return a PyTorch
  sampler with a `generator`, such as `SubsetRandomSampler`. ([#516])
- **Your own client strategies.** `build_report()` must call `super().build_report()`.
  When a running device starts a new run, `context.state` is emptied and `setup` runs
  again. ([#470], [#472])
- **Your own models.** Hermes, MOON and the GAN code do not work with a model that shares
  one tensor between layers. ([#465]) If you pass your own `model_fn` to APFL, it must build
  the same layers as the global model. ([#504])
- **Homomorphic encryption.** Create the keys once before you start:
  `uv run --locked python -m plato.utils.homo_enc`. Set `server.do_test = false` and
  `clients.do_test = true`. Models that share one tensor between layers, such as GPT-2,
  are refused. ([#426], [#465])
- **QSGD compression** is much faster, accepts large embeddings and has a setting for the
  number of levels, [`quantization_level`](configurations/clients.md). It no longer
  rounds tensors with fewer than two dimensions. Its messages have a new format, and
  the old one is not supported. ([#486])
- **Split learning.** Momentum now works, so the steps are larger and you may need a
  lower learning rate. `trainer.epochs` has no effect: each batch
  is trained once. `ReduceLROnPlateau` and timm's `plateau` stop with an error. ([#496])
  The server saves a checkpoint at the end of each client's turn and in the last round,
  not after every batch. Over its full length, the CIFAR-10 example writes about 21 GB
  instead of 2 TB. `--resume` repeats a turn that was interrupted. ([#507])
  If your config sets a target accuracy, set `server.do_test = true`, as the CIFAR-10
  example now does. The run then stops at the target. In 1.4.3 it never did, because the
  recorded accuracy was always 0. With `false`, the server still tests after each turn,
  but ignores the target. ([#510])
- **FedEMA.** The setting `compute_scale_before_round` is gone. A config that still sets
  it runs, but the setting has no effect. ([#497])
- **Settings with the value `false`.** `server.use_https = false` and
  `algorithm.cross_silo = false` now mean off. In 1.4.3, Plato took them as on.
  Settings that nothing read, such as `results.plot`, are gone from the shipped configs.
  Your own files can keep them. ([#506])
- **LoRA.** `fedavg_lora` without a `[parameters.lora]` section stops with an error. A
  finished run also saves a normal PEFT folder. ([#437])
- **FedUnlearning.** The config is now `fedunlearning_MNIST_lenet5.toml` and uses Adam.
  FedUnlearning refuses `synchronous = false`. ([#454])
- **Learning-rate milestones.** `milestone_steps` and `warmup_steps` accept only whole
  epochs, such as `"80ep,120ep"`. Values with batches, such as `"2000it"` or
  `"120ep50it"`, stop with an error. ([#429])
- **torchvision models.** Use `model_type = "torchvision"` instead of `"torch_hub"`,
  and set `num_classes` in `[parameters.model]`.
- **Accuracy without tests.** With testing off, accuracy is `NaN` instead of 0. Check
  scripts that read the results. ([#427])
- **Failed runs** now exit with a nonzero status. ([#427])
- **Client models in the model folder.** Without `trainer.max_concurrency`, and always with
  MLX, 1.4.3 left each client's last model there as
  `<model>_<client>_<process ID>.safetensors`. Plato no longer does. The epochs that
  clients save with `server.request_update = true` are deleted when the run ends. Give
  each run with this setting its own base folder.
  ([#483], [#495])

**New limits.** One upload can have up to 512 MiB (`server.max_payload_bytes`). The
server also limits the updates it holds in memory (`server.max_buffered_bytes`). By
default, that limit grows with the number of clients per round and is at least 1 GiB.
Set it lower to protect a small machine. A device that you started yourself is dropped
if it does not answer the server for 150 seconds (`server.ping_timeout`). See
[Server settings](configurations/server.md). ([#427], [#458])

**Private client state.** Clients keep personal models, private layers and classifiers,
SCAFFOLD's corrections, Hermes masks, FedSCR's omitted changes, MaskCrypt's weight
estimates, kept optimizer states and the record of private training in `<model_path>/private/<session ID>/<method>/`. Each new run gets its own
session ID. Files saved by 1.4.3 are ignored. **Finish a run with the version that
started it.** You can delete the folder of a finished run. ([#462], [#475], [#489]) See
[What the client keeps](<examples/algorithms/8. Personalized Federated Learning Algorithms.md#what-the-client-keeps>).

**Resuming.** Knot and FedUnlearning refuse `--resume`, because their checkpoints do
not record which clients trained before the deletion. ([#426]) For other methods, keep the
server's checkpoints and each client's model folder. The server saves the session ID as
`session_id.txt` next to its checkpoints and uses it again when you resume. ([#451]) To
continue a finished run, raise `trainer.rounds`, by at least two for a personalized run.
([#468]) To continue a run that reached its target, change or remove the target. ([#493])

**Devices that you start yourself** (`server.disable_clients = true`) now keep the
number you give them with `-i`. They can drop out and come back. ([#427]) In split
learning, a device that disconnects during its turn starts a new turn later. ([#499]) See the
[Deployment Guide](deployment.md).

## Removed

The [archive](examples/archived.md) lists every removed part with its last source and
alternatives. Most old config names stop with a message that points there.

| Removed | Why | Use instead |
| --- | --- | --- |
| [Multi-party computation](examples/archived.md#mpc) ([#459]) | It did not hide updates. See [Privacy fixes](#privacy-fixes). | Nothing. Plato has no secure aggregation. |
| [`model_randomized_response`](examples/archived.md#model-randomized-response) and [`feature_additive_noise`](examples/archived.md#feature-additive-noise) ([#442]) | They did not give the privacy they claimed. | [Private training](configurations/trainer.md), which protects single training examples |
| [MoCoV2](examples/archived.md#moco), [SimSiam](examples/archived.md#simsiam), [SwAV](examples/archived.md#swav), [SMoG](examples/archived.md#smog) ([#448]) | They overlapped with the examples we kept. | SimCLR, BYOL or Calibre |
| [GPT-2 split learning](examples/archived.md#split-learning-gpt2) ([#449]) | The dataset no longer loads, and tokens of different rows were mixed. | The CIFAR-10 example, for the protocol only |
| [BERT on Shakespeare](examples/archived.md#bert-shakespeare) | BERT could see the words it had to predict. | [Qwen3 fine-tuning](<examples/case-studies/6. Qwen3 Federated LoRA.md>) |
| [Sub-FedAvg](examples/archived.md#sub-fedavg), [SubCS](examples/archived.md#subcs), [FedSaw](examples/archived.md#fedsaw) ([#449]) | The first two reset their mask each round. FedSaw overlapped with Tempo. | FedSCR for pruning, Tempo for three layers |
| [Attack-adaptive aggregation](examples/archived.md#attack-adaptive) ([#449]) | It used random weights without a separately trained model. | AsyncFilter |
| [Older examples](examples/archived.md#cs-maml): CS-MAML, FL-MAML, FjORD, norm bounding ([#449]) | They no longer ran, or combined updates incorrectly. | See the archive |
| [FedTP](examples/archived.md#fedtp), [FedRLNAS](examples/archived.md#fedrlnas), [pFedRLNAS](examples/archived.md#pfedrlnas) and the [ViT models](examples/archived.md#legacy-vit) | They relied on old or copied outside code. | torchvision models, where they fit |
| [Reinforcement learning on the server](examples/archived.md#rl-utils) ([#440]) and [FEI](examples/archived.md#fei) | They used an old interface, and FEI did not match its paper. | An aggregation strategy for your own weights |
| [Nine FedAvg configs](examples/archived.md#cifar10-test-enhance) ([#441]) and [Wide ResNet](examples/archived.md#cifar10-wideresnet) ([#429]) | They were copies or could not run. | The configs named in the archive |
| [PyTorch Hub models](examples/archived.md#torch-hub), the [AdaHessian optimizer](examples/archived.md#adahessian) and the [modality samplers](examples/archived.md#modality-samplers) | They downloaded unpinned code, served one config, or did not work. | torchvision, Adam, another sampler |

## New

- [FedALA](<examples/algorithms/8. Personalized Federated Learning Algorithms.md#fedala>)
  and [pFedGraph](<examples/algorithms/8. Personalized Federated Learning Algorithms.md#pfedgraph>)
  for personalized models.
- [FedDF](<examples/algorithms/1. Server Aggregation Algorithms.md#feddf>), which combines
  client models by distillation on the server.
- [DiLoCo](<examples/algorithms/1. Server Aggregation Algorithms.md#diloco>), with an outer
  optimizer on the server and a fixed number of local steps in each round. ([#415])
- LoRA fine-tuning of [Qwen3](<examples/case-studies/6. Qwen3 Federated LoRA.md>), and full
  fine-tuning of [SmolLM2](<examples/case-studies/4. Server-side Lighteval for SmolLM2.md>).
- Training on [chat conversations](configurations/data.md) from Hugging Face datasets.
- Language-model benchmarks on the server after each round, with
  [Lighteval](configurations/evaluation.md).

## Known problems

- **Split learning with `--resume`:** the server continues with its trained layers, but
  clients that were restarted too, such as those of a simulation, begin again with new,
  untrained layers. In one CIFAR-10 run, mean accuracy over the next five turns was
  47.1%, against 51.5% when the clients kept their layers.
- **Private training:** if clients share records, you must account for that yourself. The
  logged epsilon leaves out the steps of a training process that was killed, for example
  because memory ran out.
- **Language models trained on chat or LoRA data:** the server weights each client by its
  number of rows, not by its number of tokens. This matters if some clients have much
  longer texts.
- **FedEMA with `--resume`:** the blending scales are not saved. Each client starts once
  more from the plain global model, and its scale is then measured again.
- **Homomorphic encryption:** the model that the server saves still has its initial
  weights, because the trained model stays encrypted. These runs cannot be resumed.
- **Stopping the server during a test** can leave that round without a checkpoint.
  `--resume` then repeats the round.
- **Trusted networks only:** Plato still uses pickle for its messages. Anyone who can
  reach the server port can run code on the server. See the
  [Deployment Guide](deployment.md).

[#408]: https://github.com/TL-System/plato/pull/408
[#415]: https://github.com/TL-System/plato/pull/415
[#417]: https://github.com/TL-System/plato/pull/417
[#418]: https://github.com/TL-System/plato/pull/418
[#425]: https://github.com/TL-System/plato/pull/425
[#426]: https://github.com/TL-System/plato/pull/426
[#427]: https://github.com/TL-System/plato/pull/427
[#429]: https://github.com/TL-System/plato/pull/429
[#430]: https://github.com/TL-System/plato/pull/430
[#431]: https://github.com/TL-System/plato/pull/431
[#432]: https://github.com/TL-System/plato/pull/432
[#433]: https://github.com/TL-System/plato/pull/433
[#435]: https://github.com/TL-System/plato/pull/435
[#437]: https://github.com/TL-System/plato/pull/437
[#439]: https://github.com/TL-System/plato/pull/439
[#440]: https://github.com/TL-System/plato/pull/440
[#441]: https://github.com/TL-System/plato/pull/441
[#442]: https://github.com/TL-System/plato/pull/442
[#443]: https://github.com/TL-System/plato/pull/443
[#444]: https://github.com/TL-System/plato/pull/444
[#445]: https://github.com/TL-System/plato/pull/445
[#446]: https://github.com/TL-System/plato/pull/446
[#448]: https://github.com/TL-System/plato/pull/448
[#449]: https://github.com/TL-System/plato/pull/449
[#451]: https://github.com/TL-System/plato/pull/451
[#452]: https://github.com/TL-System/plato/pull/452
[#453]: https://github.com/TL-System/plato/pull/453
[#454]: https://github.com/TL-System/plato/pull/454
[#455]: https://github.com/TL-System/plato/pull/455
[#456]: https://github.com/TL-System/plato/pull/456
[#457]: https://github.com/TL-System/plato/pull/457
[#458]: https://github.com/TL-System/plato/pull/458
[#459]: https://github.com/TL-System/plato/pull/459
[#460]: https://github.com/TL-System/plato/pull/460
[#461]: https://github.com/TL-System/plato/pull/461
[#462]: https://github.com/TL-System/plato/pull/462
[#463]: https://github.com/TL-System/plato/pull/463
[#464]: https://github.com/TL-System/plato/pull/464
[#465]: https://github.com/TL-System/plato/pull/465
[#466]: https://github.com/TL-System/plato/pull/466
[#468]: https://github.com/TL-System/plato/pull/468
[#469]: https://github.com/TL-System/plato/pull/469
[#470]: https://github.com/TL-System/plato/pull/470
[#471]: https://github.com/TL-System/plato/pull/471
[#472]: https://github.com/TL-System/plato/pull/472
[#473]: https://github.com/TL-System/plato/pull/473
[#474]: https://github.com/TL-System/plato/pull/474
[#475]: https://github.com/TL-System/plato/pull/475
[#476]: https://github.com/TL-System/plato/pull/476
[#479]: https://github.com/TL-System/plato/pull/479
[#482]: https://github.com/TL-System/plato/pull/482
[#483]: https://github.com/TL-System/plato/pull/483
[#484]: https://github.com/TL-System/plato/pull/484
[#485]: https://github.com/TL-System/plato/pull/485
[#486]: https://github.com/TL-System/plato/pull/486
[#488]: https://github.com/TL-System/plato/pull/488
[#489]: https://github.com/TL-System/plato/pull/489
[#490]: https://github.com/TL-System/plato/pull/490
[#491]: https://github.com/TL-System/plato/pull/491
[#493]: https://github.com/TL-System/plato/pull/493
[#494]: https://github.com/TL-System/plato/pull/494
[#495]: https://github.com/TL-System/plato/pull/495
[#496]: https://github.com/TL-System/plato/pull/496
[#497]: https://github.com/TL-System/plato/pull/497
[#499]: https://github.com/TL-System/plato/pull/499
[#500]: https://github.com/TL-System/plato/pull/500
[#501]: https://github.com/TL-System/plato/pull/501
[#502]: https://github.com/TL-System/plato/pull/502
[#504]: https://github.com/TL-System/plato/pull/504
[#505]: https://github.com/TL-System/plato/pull/505
[#506]: https://github.com/TL-System/plato/pull/506
[#507]: https://github.com/TL-System/plato/pull/507
[#508]: https://github.com/TL-System/plato/pull/508
[#509]: https://github.com/TL-System/plato/pull/509
[#510]: https://github.com/TL-System/plato/pull/510
[#511]: https://github.com/TL-System/plato/pull/511
[#515]: https://github.com/TL-System/plato/pull/515
[#516]: https://github.com/TL-System/plato/pull/516
[#517]: https://github.com/TL-System/plato/pull/517
[#519]: https://github.com/TL-System/plato/pull/519
[14ce22af]: https://github.com/TL-System/plato/commit/14ce22af
