# Escaping Parameter Space: Tight Generalization Bounds via Representation Quality

Niclas Göring, Shuofeng Zhang, Branton DeMoss, Ard A. Louis · NeurIPS 2026

[![Poster](poster/escaping_parameter_space_poster.png)](poster/escaping_parameter_space_poster.pdf)

*Click the poster for the [PDF](poster/escaping_parameter_space_poster.pdf).*

This repository certifies the test error of a trained network through its last hidden
representation. No parameter count, weight norm, compression or posterior over weights enters the
bound. With probability at least $1-\delta-\delta'$, simultaneously for all folds $j$ and all $k$ in the grid,

```math
\Pr\big[\hat f^{\,\mathrm{full}}(X) \neq Y\big] \;\le\;
\underbrace{\mathrm{kl}^{-1}_+\big(\hat R_j^{(k)}, c_j\big)}_{\text{Q1}} +
\underbrace{\mathrm{kl}^{-1}_+\big(\hat D_j^{(k)}, c_j\big)}_{\text{Q2}} +
\underbrace{\mathrm{kl}^{-1}_+\big(\hat\Delta_j, c_m\big)}_{\text{Q3}}
```

| Term | Question | Measured by |
|---|---|---|
| Q1 | Can a simple classifier in representation space predict the labels? | error of a k-NN decoder on a held-out fold |
| Q2 | Does that classifier agree with the network? | disagreement of decoder and network on the same fold |
| Q3 | Is training stable when a fold is removed? | disagreement of fold model and full model on unlabelled inputs |

## Installation

```bash
git clone https://github.com/NiclasGoering/escaping-parameter-space.git
cd escaping-parameter-space
pip install -e .          # Python 3.10 or newer
```

## Redraw the paper's tables and figures

`results/` holds the measurements behind every table and figure, so nothing has to be retrained:

```bash
python plots/make_tables.py       # prints Tables 1, 2 and 3
python plots/make_figures.py      # writes Figures 1b, 2, 3 and 4 to figures/
```

## Rerun the experiments

| Paper | Command | Networks trained |
|---|---|---|
| Table 1 | `python experiments/transfer.py` | none (nine frozen backbones) |
| Tables 2 and 3 | `python experiments/cross_fit.py configs/table2_table3.yaml --gpus 0,1,2,3` | 72 runs × 6 |
| Figure 1b | `python experiments/cross_fit.py configs/figure1b.yaml --gpus 0,1,2,3` | 21 runs × 6 |
| Figure 2 | `python experiments/width_sweep.py --gpus 0,1,2,3` | 144 |
| Figure 3 | `python experiments/repulsion.py configs/figure3.yaml --gpus 0,1,2,3` | 4 |
| Figure 4 | `python experiments/weight_noise.py --gpus 0,1,2,3` | 7 |

- Each script runs one job per listed GPU, skips finished jobs on restart, and writes to `outputs/`
  in the format of `results/`. To plot your own runs, add `--results outputs` to the plotting commands.
- The reported runs took about 120 GPU-hours for Tables 2 and 3 and 11 for Figure 1b.
- MNIST, CIFAR and SVHN are downloaded to `data/` (set `REPBOUND_DATA` to change this). Table 1 also
  needs ImageNet: accept the terms of
  [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k), log in to Hugging Face, and
  run `pip install -e ".[imagenet]"`. For the CIFAR columns alone, add `--datasets cifar10 cifar100`.
- The configs contain the settings stored with the reported runs. Where the paper's appendix lists
  other values, the configs are the ones that produced the numbers.

## Certify your own representation

If the feature map was not trained on the target data, the error of the k-NN decoder can be certified
from features and labels alone:

```python
import torch
from repbound.bounds import K_GRID, transfer_bound
from repbound.knn import knn_predict

# features: (n, d) tensor, labels: (n,) tensor, in random order
split = int(0.8 * len(features))
predictions = knn_predict(features[:split], labels[:split], features[split:], K_GRID, num_classes=10)
errors = {k: (p != labels[split:]).float().mean().item() for k, p in predictions.items()}
bound = min(transfer_bound(e, len(labels) - split, num_k=len(K_GRID), delta=0.05) for e in errors.values())
print(f"With 95 % confidence, the best decoder errs on at most {100 * bound:.1f} % of new inputs.")
```

For a network trained on the same data, use the cross-fit certificate in
[`experiments/cross_fit.py`](experiments/cross_fit.py).

## Layout

```
repbound/       bounds, k-NN decoder, models, data and training helpers
experiments/    one script per experiment
configs/        settings of the reported runs
results/        measurements behind the tables and figures
plots/          tables and figures from results/
tests/          pip install -e ".[test]" && pytest
```

## Citation

```bibtex
@inproceedings{goring2026escaping,
  title     = {Escaping Parameter Space: Tight Generalization Bounds via Representation Quality},
  author    = {G{\"o}ring, Niclas and Zhang, Shuofeng and DeMoss, Branton and Louis, Ard A.},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
