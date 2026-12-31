# The study behind Favor 2

These are the scripts and results behind the [research page of Favor](https://iqua.ece.toronto.edu/research/favor/).
The study used its own fast simulator (`sim.py`, `fed.py`), which trains many small models at once on a graphics card.
The example's [`train_agent.py`](../train_agent.py) and [`favor2_simulator.py`](../favor2_simulator.py) are its cleaned-up
successors. The two agents shipped with the example were trained with the scripts in this folder. Use the example for your own
work and this folder to see how the numbers came about.

**What you need:** a CUDA graphics card for the scripts (the study used one RTX 4000 Ada with 20 GB), no card for `make_csv.py`
and `page_numbers.py`, and R with `ggplot2` and `ggpattern` for the charts. Run everything in this folder:

```bash
cd examples/client_selection/favor2/study
mkdir -p runtime/mnist runtime/fashion
uv run python -c 'from torchvision.datasets import MNIST, FashionMNIST as F; [d("../../../../runtime/data", download=True) for d in (MNIST, F)]'
M=../mnist-agent.safetensors F=../fashionmnist-agent.safetensors FASHION=../../../../runtime/data/FashionMNIST/raw
```

All scripts read the images from `runtime/data` in the top folder of Plato and write to `runtime/` here.

**Charts and tables.** Times are from the logs, on a card shared with other runs; those of the original Favor are for a CPU.

| On the page | Script | Command | Result in `results/` | Time |
| --- | --- | --- | --- | --- |
| Accuracy after each round and rounds to a target, simulator | `play.py` | `uv run play.py --data mnist --seeds 300-319 --orders 0,1,2 --methods random,est10,$M --out runtime/final-mnist.json`, and with `fashion` and `$F` | `final-*.json`, `final.log` | 13 and 19 min |
| Accuracy and rounds in Plato, against Oort and AFL | [`compare.py`](../compare.py) | the loop in the [guide](../../../../docs/content/docs/methods/client-selection.mdx), then `uv run make_csv.py results runtime ../../../../runtime/favor2-comparison/results` | `favor2-plato.csv` | not in the logs |
| What makes it work: practice | `oneround.py` | `uv run oneround.py --data mnist --algo mc --minutes 50 --name runtime/practice-mnist`, and with `fashion`, `--rounds 60 --every 6` | `practice-*.log` | 51 min, both at once |
| What makes it work: agents with parts left out | `fit.py` | `uv run fit.py runtime/practice-mnist-memory.pt runtime/mnist mc:4000,dqn:4000,mc@noglobal:3000,mc@nocontact:2000,mc@nohistory:3000,mc@contactonly:3000,mc@blind:3000`, and with `fashion` | `fit-*.log` | 18 s to 2 min each in the logs, and about as long again for the final fit |
| What helps at once | `oneshot.py` | `uv run oneshot.py --agents $M,runtime/mnist/dqn.safetensors,runtime/mnist/mc@noglobal.safetensors`, after `fit.py` | `oneshot-mnist.log` | not in the log |
| What lasts | `branch.py` | `uv run branch.py --agent $M --at 2,7 --out runtime/branch-mnist.json` | `branch-mnist.json`, `.log` | 7 min |
| We built Favor again | [`favor.py`](../../favor/favor.py) | [three commands](../../favor/results/README.md) | [`favor-mnist.csv`](../../favor/results/favor-mnist.csv) | 15 to 20 min a run |

**Numbers in the text**

| On the page | Script | Command | Result in `results/` | Time |
| --- | --- | --- | --- | --- |
| Oort with 0.3 and 0.9 | `oort_exploration.py` | `uv run oort_exploration.py --out runtime/oort-exploration.json` | `oort-exploration.json` | not recorded |
| First contact of another device | `play.py` | `uv run play.py --methods random,est10,$M,${M}:shuffle --out runtime/dev-mnist.json`, and with `--data fashion` and `$F` | `leak-*.json`, `dev-*.json` | 2 min each for `leak-*.json`, which has only the exchanged contacts; not recorded for the rest |
| Remembering earlier groups | `play.py` | `uv run play.py --methods labels,labels:past=0.5,labels:past=1,labels:rest=5,labels:own=0.5 --out runtime/yardsticks-mnist.json` | `yardsticks-mnist.json` | not recorded |
| Single models and their group | `probe.py` | `uv run probe.py --policies random --seeds 1 --rounds 20 --probe 3,6,10,15,20 --subsets 400 --out runtime/probe-share80.json` | `probe-share80.json` | not recorded |
| Strong and mild unevenness | `probe.py` | `uv run probe.py --alpha 0.1 --policies random,est10 --seeds 1,2,3,4,5 --rounds 40 --out runtime/probe-mnist-0.1.json`, and with `--alpha 0.3 --seeds 1,2,3`; for Fashion-MNIST add `--mnist $FASHION --rounds 60` | `probe-*-0.1-*`, `probe-*-0.3` | 4 to 21 min a file |
| Reading the shares of the labels | `probe.py` | `uv run probe.py --model lenet5 --alpha 0.1 --policies labels,est10,random --seeds 1,2,3,4,5 --rounds 50 --out runtime/probe-mnist-lenet5.json`, and for Fashion-MNIST with `--mnist $FASHION --rounds 60` | `probe-*-lenet5.log` | 16 and 20 min |

`uv run make_csv.py` turns `results/` into the CSV files of the charts (`results/favor2-*.csv`) and prints the numbers behind them.
`uv run page_numbers.py` prints the other numbers. `Rscript favor2-results.R` and `Rscript favor2-plato.R` draw the charts
into `runtime/`.

**Names.** `est10` is the even mix, which reads the labels from the first contact of 10 batches. `labels` is the even mix with the
true labels. `mc` is the learning of Favor 2: each pick aims at the reward of its finished group. `dqn` and `ppo` are other ways to
learn that Favor 2 does not use. `@nohistory`, `@noglobal` and `@nocontact` leave out a part of the state, `@contactonly` keeps only
the first contact, and with `@blind` a pick does not see the earlier ones. `match` picks devices whose weights together are closest to the mean of all devices, and `kcenter` is K-Center.
`oort-paper` lowers the exploration factor from 0.9 to 0.2 as in the paper on Oort. In the JSON files of `play.py`, the numbers 0, 1 and 2
are the three runs for each split, `test` is the accuracy on the test images and `val` on the server's 2,000 images. Splits 200 to
219 (`dev-*`) served for development, 300 to 319 (`final-*`) only for the final test.

**What to expect.** A second run gives slightly different numbers, because rounding and the order of random draws depend on the card, on
PyTorch and on which methods run together. `oneround.py` stops by time: the stored runs did 11 batches of splits for
MNIST and 9 for Fashion-MNIST. It also writes the states of the practice, `runtime/practice-*-memory.pt` (29 MB for MNIST), which are not
stored here. In the logs we removed warnings of Python packages and put in the present names of the agents. `dev-*.json` keeps only the
methods on the page, and `branch-mnist.json` only the accuracies, without the groups and their labels. The commands of the final test
are those of the study. We put the others together from the logs and the settings of the scripts. The stored files for strong unevenness
(`probe-*-0.1-*`) come from three separate runs each. `probe-share80.json` was made with an earlier version of `probe.py`, which drew
fewer random numbers, so a new run compares other groups after the first of the five points.
