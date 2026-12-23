"""Width sweep of a CIFAR-10 ResNet-18 under label noise (Figure 2).

Decomposes the test error of each network into

* Q1: test error of the k-NN decoder on the last hidden representation, at the k that minimises it;
* Q2: disagreement between that decoder and the network on the test set.

"Width" is the number of channels of the first stage; the later stages have 2x, 4x and 8x as many.
Fractional widths are rounded to the nearest integer number of channels.

    python experiments/width_sweep.py --gpus 0,1,2

Finished runs are skipped on restart. All results are merged into outputs/figure2.json.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from repbound.bounds import K_GRID
from repbound.data import load_dataset, make_loader
from repbound.jobs import parse_gpus, run_jobs
from repbound.knn import knn_predict
from repbound.models import CifarResNet18
from repbound.training import (
    error_rate,
    extract,
    read_json,
    seed_everything,
    train_epoch,
    write_json,
)

WIDTHS = (1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 8, 10, 12, 16, 20, 24, 32)
LABEL_NOISE = (0.0, 0.1, 0.2)
SEEDS = (42, 43, 44)
EPOCHS = 400
BATCH_SIZE = 128
LR = 0.1
MOMENTUM = 0.9


def add_label_noise(labels: list[int], fraction: float, seed: int) -> list[int]:
    """Replace each label, with probability ``fraction``, by one drawn uniformly from all classes."""
    labels = np.array(labels)
    rng = np.random.RandomState(seed)
    noisy = rng.rand(len(labels)) < fraction
    labels[noisy] = rng.randint(0, 10, size=noisy.sum())
    return labels.tolist()


def run_one(width: float, noise: float, seed: int, epochs: int, device: torch.device) -> dict:
    seed_everything(seed)
    # No augmentation and no weight decay: the interpolation threshold stays visible.
    train_set = load_dataset("cifar10", train=True)
    train_set.targets = add_label_noise(train_set.targets, noise, seed)
    test_set = load_dataset("cifar10", train=False)
    train_loader = make_loader(train_set, BATCH_SIZE, shuffle=True)

    channels = max(1, round(width))
    model = CifarResNet18(width=channels).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        train_epoch(model, train_loader, optimizer, device)
        scheduler.step()

    # The decoder's reference set is the training set with its (noisy) training labels.
    ref_features, ref_predictions, ref_labels = extract(model, make_loader(train_set, 256), device)
    features, predictions, labels = extract(model, make_loader(test_set, 256), device)
    decoded = knn_predict(ref_features, ref_labels, features, K_GRID, num_classes=10)
    best_k = min(K_GRID, key=lambda k: error_rate(decoded[k], labels))

    return {
        "width": width,
        "channels": channels,
        "num_params": sum(p.numel() for p in model.parameters()),
        "label_noise": noise,
        "seed": seed,
        "train_accuracy": 1.0 - error_rate(ref_predictions, ref_labels),
        "test_error": error_rate(predictions, labels),
        "q1": error_rate(decoded[best_k], labels),
        "q2": error_rate(decoded[best_k], predictions),
        "best_k": best_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", default="", help="comma-separated GPU ids, one run per GPU")
    parser.add_argument("--widths", type=float, nargs="+", default=WIDTHS)
    parser.add_argument("--label-noise", type=float, nargs="+", default=LABEL_NOISE)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--run", nargs=3, metavar=("WIDTH", "NOISE", "SEED"), help="execute one run in this process")
    args = parser.parse_args()

    def path(width: float, noise: float, seed: int) -> Path:
        return args.out / "figure2" / f"width{width:g}_noise{noise:g}_seed{seed}.json"

    if args.run:
        width, noise, seed = float(args.run[0]), float(args.run[1]), int(args.run[2])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        write_json(path(width, noise, seed), run_one(width, noise, seed, args.epochs, device))
        return

    grid = list(itertools.product(args.widths, args.label_noise, args.seeds))
    options = ["--out", str(args.out), "--epochs", str(args.epochs)]
    jobs = {
        path(*point).stem: [__file__, *options, "--run", *map(str, point)]
        for point in sorted(grid, reverse=True)  # widest networks first: they take longest
        if not path(*point).exists()
    }
    run_jobs(jobs, parse_gpus(args.gpus))
    write_json(args.out / "figure2.json", [read_json(path(*point)) for point in grid])


if __name__ == "__main__":
    main()
