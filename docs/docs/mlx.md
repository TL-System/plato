# Native MLX on Apple Silicon

Plato's native MLX path runs LeNet-5 on MNIST with sample-weighted FedAvg.
The bounded native validation covers float32 training on Apple CPU and Metal,
evaluation, parameter transport, and weight restoration. Use Python 3.14, the
project's default and CI interpreter. Linux CI covers the core suite; native
MLX qualification requires an Apple Silicon Mac with working Metal and macOS
15 or newer.

## Install and run

Run from the repository root:

```bash
uv sync --locked --python 3.14 --extra mlx
uv run --locked --extra mlx python plato.py --config configs/MNIST/fedavg_lenet5_mlx.toml
```

The first run downloads MNIST. Add `--cpu` for Apple CPU execution. With no
device flag, the trainer preserves MLX's native default device, normally Metal
on Apple Silicon; it does not infer a CPU override from PyTorch's device
selection. `--mps` explicitly requests Metal and fails if it is unavailable.

The supplied config selects `trainer.type = "mlx"`, `algorithm.type =
"mlx_fedavg"`, `trainer.model_framework = "mlx"`, and `framework = "mlx"` in the
algorithm and `parameters.model` sections. Start by copying that config and changing only the
settings you need. Changing a PyTorch model's framework field does not convert
its architecture or weights into MLX.

The example samples two logical clients per round from ten, with
`trainer.max_concurrency = 1`: one physical client worker is reused for their
local training. Payload communication is simulated by default. To send actual
socket payloads, set this in your copied config:

```toml
[clients]
comm_simulation = false
```

Keep the supplied `safetensor_encode` client outbound processor and
`safetensor_decode` server inbound processor. The native socket test exercises
the actual entrypoint and codec with two unequal client sample counts and two
physical clients. The shipped MNIST entrypoint has separate bounded validation
with one reused worker. These are local tests, not distributed fleet or
multi-worker performance qualification. `server.simulate_wall_time` controls
simulated timing separately from payload transport.

## Reproducibility and training controls

These optional values belong in `[trainer]`:

```toml
model_seed = 17
training_seed = 29
clip_grad_norm = 2.0
```

`model_seed` scopes model construction so independent trainer factories can
start from the same parameters. It does not reinitialize a model instance
already supplied by the caller. `training_seed` derives separate random streams
from the logical client ID, federated round, and local epoch, independent of
the physical worker's process ID or assignment order. The seeded scopes restore
the caller's Python, NumPy, PyTorch CPU, and MLX random state when they finish.
Keep data partitioning and server selection seeds fixed as well when replaying
an experiment. Replay assumes the same environment; CPU and Metal comparisons
use numerical tolerances rather than a bitwise guarantee.

Omitting either seed preserves that operation's legacy unseeded behavior.

The order of the training samples follows `data.random_seed` and the round, as in
PyTorch training, and changes in every epoch. It does not need `training_seed`.

Clipping is also off unless requested: `clip_grad_norm` applies global gradient
norm clipping before the optimizer update. Its value must be finite and
nonnegative; zero is valid. When enabled, nonfinite gradients or norms raise an
error before the update. Custom training-step strategies own their clipping
behavior.

Set the optimizer name in `trainer.optimizer` and its arguments in
`[parameters.optimizer]`. Names are case-insensitive. The MLX 0.33.0 constructor
options used by this backend are:

| Optimizer | Options in addition to required `learning_rate` |
| --- | --- |
| `adam` | `betas`, `eps`, `bias_correction` |
| `adamw` | `betas`, `eps`, `weight_decay`, `bias_correction` |
| `sgd` | `momentum`, `weight_decay`, `dampening`, `nesterov` |
| `momentum` | Same as `sgd`; an explicit `momentum` value is required |
| `rmsprop` | `alpha`, `eps` |
| `lion` | `betas`, `weight_decay` |

Arguments pass directly to MLX; PyTorch option names and defaults are not
translated. For example:

```toml
[trainer]
optimizer = "momentum"

[parameters.optimizer]
learning_rate = 0.01
momentum = 0.9
```

The reference config uses Adam with `learning_rate = 0.001`. Training is eager:
each step materializes the loss, model state, and optimizer state. Requesting
`DefaultMLXTrainingStepStrategy(jit=True)` raises an error because compiled
execution is not qualified. The default loss is cross entropy, evaluation
returns classification accuracy, and the default scheduler performs no update.
The PyTorch scheduler, mixed-precision, and gradient-accumulation settings do
not imply equivalent MLX support.

## Models, transport, and extension hooks

`ComposableMLXTrainer` accepts a native `mlx.nn.Module` or a factory returning
one, with MLX-specific strategy interfaces. Factory construction, training,
evaluation, and parameter restoration use the trainer's selected stream.
Prefer a factory when the trainer must control initialization and placement;
already constructed lazy work retains its original placement.

Training switches the model to training mode. Evaluation temporarily switches
to evaluation mode and restores each submodule's previous mode, including when
evaluation raises an exception. BatchNorm and dropout state handling has
focused native coverage, but this does not qualify additional production
architectures beyond LeNet-5.

Parameter extraction produces owned NumPy snapshots. Trees may contain nested
dictionaries, lists, tuples, array leaves, and `None`. MLX FedAvg checks the
whole tree's container types, keys, sequence lengths, and array shapes before
arithmetic or model restoration. Reports and payloads must have matching counts,
and sample weights must be finite and nonnegative. FedAvg raises `ValueError`
if the total sample count of the model updates is zero. Individual zero-weight
reports are allowed. Floating aggregation follows client sample counts, with
result dtypes aligned to the reference tree.

Server hooks have a **positional contract**: a replacement weight tree at index
`i` must still correspond to the report and logical client at index `i`.
`weights_received`, `on_weights_received`, and selection-strategy
`on_reports_received` extensions must preserve this association. The MLX path
validates again after hooks, rejects observable reordering of original payloads
or report objects and changes to client IDs, and stops before aggregation when
validation fails. Unlabeled deep copies cannot prove semantic correspondence:
same-schema replacements remain the hook author's responsibility. Validation
does not roll back arbitrary side effects performed by a hook.

The qualified training dtype is float32. Float16 has host-transport coverage
only; native bfloat16 host transport is explicitly rejected without a silent
cast. Checkpoints contain model parameters in safetensors and run history in a
`.pkl` sidecar. Optimizers are recreated for each local training run; optimizer,
RNG, and scheduler state are not saved for full or mid-training resume. Wall-clock
model retrieval is unimplemented. MLX-LM, LoRA, broad model/algorithm parity,
and mixed-framework weight conversion are outside this support scope.

## Run native checks

Use an Apple Silicon Mac with working CPU and Metal devices. Install the MLX
extra and test group, then pass the native directory explicitly.

```bash
uv sync --locked --python 3.14 --extra mlx --group test
uv run --no-sync --python 3.14 python -m pytest tests/mlx_native -ra
```

For a focused run, pass a file and a normal pytest filter.

```bash
uv run --no-sync --python 3.14 python -m pytest tests/mlx_native/test_phase3_controls.py -k clipping -ra
```

Ordinary `pytest tests` leaves the native directory out of collection, even
with MLX installed. The Linux CI workflows cannot exercise Metal. Run the
full native directory locally after changing MLX behavior. Collection alone
does not exercise either device.

To run the [core suite](development.md#fast-ci-and-full-qualification) as
well, install `test-model-search` and pass both paths.

```bash
uv run --locked --extra mlx --group test-model-search python -m pytest tests tests/mlx_native -ra
```
