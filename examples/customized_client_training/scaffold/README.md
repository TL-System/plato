# SCAFFOLD

This example uses server and client control variates to correct local updates.
It implements the corrected Option II update from Karimireddy et al.,
“[SCAFFOLD: Stochastic Controlled Averaging for Federated Learning][paper],”
ICML 2020, Algorithm 1 and equations (3)–(5).

From the repository root, install the dependencies and run the MNIST example:

```bash
uv sync
uv run python examples/customized_client_training/scaffold/scaffold.py \
  -c examples/customized_client_training/scaffold/scaffold_MNIST_lenet5.toml
```

The configuration downloads MNIST and trains LeNet-5 with five clients, two
selected per round, three local epochs, and up to five rounds. It uses SGD with
`lr = 0.01`, `momentum = 0.9`, and `weight_decay = 0.0`.
`trainer.max_concurrency = 2` selects spawned local training workers. Add `--cpu`
to use the CPU, or `-b /path/to/new-run` to choose a separate base directory for
data, models, checkpoints, and results. Copy the TOML before changing an
experiment's settings.

For a round starting from model parameters $x$, let $y$ be the local parameters,
$c$ the received server control, and $c_i$ the client's previous control. With
vanilla SGD (no momentum or weight decay, and `maximize = false`), the local
update is

$$
y \leftarrow y - \eta(g - c_i + c).
$$

The strategy applies $-\eta(c-c_i)$ after the optimizer update. After $K > 0$
completed optimizer updates, it computes

$$
c_i^{\mathrm{new}} = c_i - c + \frac{x-y}{K\eta},
\qquad \Delta c_i = c_i^{\mathrm{new}} - c_i.
$$

These signs follow the main algorithm and equations (3)–(5) in the
[versioned paper][paper], rather than the reversed control terms in appendix
equation (19). For constant-rate vanilla SGD, summing the local updates makes
$c_i^{\mathrm{new}}$ the mean of the gradients used in those updates.
`SCAFFOLDUpdateStrategyV2` is a compatibility name for this same corrected
Option II implementation. True Option I, which evaluates gradients at $x$ in
an additional pass, is not implemented.

The learning rate comes from the actual optimizer at each update. Every group
containing trainable model parameters must use the same finite, positive scalar
rate, and that rate must remain constant throughout a local round. A different
constant rate is allowed in the next round. Unequal group rates and within-round
rate changes are rejected before the affected update. A later scheduler or
optimizer hook cannot replace the rate already used for a completed update.

$K$ counts optimizer updates, not minibatches or epochs. With gradient
accumulation, a final partial window contributes one update and one correction;
skipped updates contribute neither. If $K=0$, the client retains its control and
returns a fresh zero delta. Corrections apply to optimizer-owned trainable
parameters, including those with no gradient. Excluded trainable parameters
retain their controls and emit zero deltas; frozen parameters and model buffers
receive no control correction.

`ScaffoldCallback` installs processors that extract `[weights, server_controls]`
before training and attach `[weights, delta_ci]` afterward. The federated example
requires a valid current server control payload. Direct training accepts the
result and saves client controls only after training callbacks, end hooks, and
cleanup succeed. Spawned training returns provisional client controls, delta,
update count, and rate to the parent alongside the saved model. The parent checks the
current model/control handoff before accepting and persisting the controls.
Failed end hooks, cleanup, or worker handoffs retain the previously accepted client
controls and cannot supply a successful outbound delta; the child does not
overwrite the saved control file.

For participating clients $S$ out of a total population $N$, the server updates
its control as

$$
c \leftarrow c + \frac{1}{N}\sum_{i\in S}\Delta c_i.
$$

Here $N$ is `clients.total_clients`, not the number selected or a sample count.
Model aggregation separately retains FedAvg's sample weights: for positive
total sample count, $x_{\mathrm{new}} = \sum_{i\in S}n_i y_i / \sum_{i\in S}n_i$.
With unequal counts this differs from the paper's uniform-client model update.
The shipped momentum of `0.9` also makes the post-optimizer correction an
extension of vanilla SCAFFOLD. Other non-vanilla optimizers use this additive
correction within the same rate constraints. The paper's vanilla-SGD,
uniform-client convergence guarantees are not claimed for these extensions.

The server validates each model and control payload before staging an update,
then checks the model/control state used after receive callbacks. It commits
the model and server controls only after aggregation callbacks and final
validation succeed. Failure before that boundary clears staged controls and
preserves the previous committed model/control values. Later evaluation or
reporting failures retain the completed aggregation. This guarantee covers
model/control state; external callback side effects are not rolled back.

Client controls are owned by `SCAFFOLDUpdateStrategy` and saved as
`private/<session ID>/scaffold/<model>_<client_id>_controls.pkl` inside
`Config().params["model_path"]`, or the strategy's explicit `save_path`.
Changing a trainer's logical client ID clears its previous client's state and
loads only the assigned client's controls. Construction-time client 0 state is
never a substitute for another client.

The server gives every new run its own session ID, so a new run starts with
zero client controls, even in the same folder. Starting the server with
`--resume` continues with the saved ones. Files that earlier versions saved
elsewhere are ignored. Saved controls must contain finite floating-point
tensors of the right shapes for every trainable parameter; buffer and
frozen-parameter entries are ignored, and unknown keys are rejected.

Client control persistence and worker handoff do not provide a complete
experiment restart: they do not restore the server control, optimizer history,
random-number state, or privacy accounting state as a coordinated checkpoint.

[paper]: https://arxiv.org/pdf/1910.06378v4
