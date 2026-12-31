# Favor compared with random selection

`favor-mnist.csv` has the test accuracy after each of 40 rounds for FedAvg, K-Center and Favor, with the seeds 2 to 6 of
`server.random_seed`. These are the 15 runs behind the table in the
[guide](../../../../docs/content/docs/methods/client-selection.mdx) and on the
[research page](https://iqua.ece.toronto.edu/research/favor/). They ran for 40 rounds without a target accuracy.
A run took 15 to 20 minutes on the CPU.

`favor-devices.csv` has the ten devices that Favor chose with each seed; they were the same in all 40 rounds of a run.
`favor-training.csv` has the 40 episodes in which the agent learned, 1,493 rounds with one device each.

Train the agent first (about three hours), then define a helper for the five seeds, from the top folder of Plato:

```bash
mkdir -p runtime
uv run examples/client_selection/favor/train_agent.py -c examples/client_selection/favor/favor_MNIST_train.toml
runs() { for s in 2 3 4 5 6; do sed -e '/^target_accuracy/d' -e 's/^rounds = .*/rounds = 40/' -e "/^\[server\]/,/^\[data\]/s/^random_seed = .*/random_seed = $s/" examples/client_selection/favor/$1_MNIST.toml > runtime/$1-$s.toml; uv run examples/client_selection/favor/favor.py -c runtime/$1-$s.toml --cpu; done; }
```

The three commands:

```bash
runs fedavg
runs kcenter
runs favor
```
