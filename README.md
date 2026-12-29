# Plato: A Research Framework for Federated Learning

Plato is a framework for federated learning research with PyTorch. It simulates many
clients on one machine, describes an experiment in one TOML file, and lets you replace
one part, such as client selection, aggregation or the training step, and keep the rest.

To start, install [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.14.0
or newer and train a first model on MNIST:

```bash
git clone https://github.com/TL-System/plato.git
cd plato
uv run plato.py -c configs/MNIST/fedavg_lenet5.toml --cpu
```

The [documentation](https://iqua.ece.toronto.edu/plato/docs/) has guides, all methods with their
commands, every setting, and how to write your own method.

To cite Plato: Ningxin Su, Baochun Li, Bo Li. "[State of the Union: Towards Reproducible Performance Evaluations in Federated Learning](https://iqua.ece.toronto.edu/papers/nsu-tkde26.pdf)," in IEEE Transactions on Knowledge and Data Engineering, vol. 38, no. 9, pp. 6166-6181, September 2026.

```bibtex
@article{su2026plato,
  author  = {Ningxin Su and Baochun Li and Bo Li},
  title   = {{State of the Union: Towards Reproducible Performance Evaluations in Federated Learning}},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  volume  = {38},
  number  = {9},
  pages   = {6166--6181},
  month   = sep,
  year    = {2026}
}
```

Plato is open source under the [Apache License 2.0](https://github.com/TL-System/plato/blob/main/LICENSE).
