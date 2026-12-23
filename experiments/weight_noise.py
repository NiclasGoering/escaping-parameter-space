"""Gaussian weight noise: representation against linear readout (Figure 4).

Trains CIFAR-10 ResNet-18s that differ in activation function or in the fraction of corrupted
labels, then adds N(0, sigma^2) noise to every parameter and measures

* the accuracy of the network, on the training set it was fitted to;
* the accuracy of 5-NN in representation space, with 40,000 training images as the reference set
  and the other 10,000 as queries.

Both are averaged over 10 noise draws. For corrupted labels, accuracy is relative to the labels the
network was trained on.

    python experiments/weight_noise.py --gpus 0,1,2,3

Checkpoints and finished runs are reused on restart. All results are merged into outputs/figure4.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

from repbound.data import DATA_ROOT, make_loader
from repbound.jobs import parse_gpus, run_jobs
from repbound.knn import knn_predict
from repbound.models import CifarResNet18
from repbound.training import error_rate, extract, read_json, train_epoch, write_json

# name: (activation, fraction of corrupted training labels)
NETWORKS = {
    "relu": ("relu", 0.0),
    "silu": ("silu", 0.0),
    "gelu": ("gelu", 0.0),
    "tanh": ("tanh", 0.0),
    "relu_corrupt10": ("relu", 0.1),
    "relu_corrupt20": ("relu", 0.2),
    "relu_corrupt40": ("relu", 0.4),
}
SIGMAS = (
    1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 8e-3, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0,
)  # fmt: skip
SEED = 42
EPOCHS = 200
NOISE_DRAWS = 10
KNN_K = 5
NUM_QUERIES = 10_000


def corrupt_labels(labels: list[int], fraction: float) -> list[int]:
    """Replace a fixed fraction of the labels by a different class, drawn uniformly."""
    labels = np.array(labels)
    rng = np.random.RandomState(SEED)
    for index in rng.choice(len(labels), int(len(labels) * fraction), replace=False):
        wrong = rng.randint(0, 9)
        labels[index] = wrong + (wrong >= labels[index])
    return labels.tolist()


def load_cifar10(fraction: float, augment: bool) -> datasets.CIFAR10:
    # This experiment uses its own normalisation constants, slightly different from repbound.data.
    steps = [transforms.ToTensor(), transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))]
    if augment:
        steps = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), *steps]
    dataset = datasets.CIFAR10(DATA_ROOT, train=True, download=True, transform=transforms.Compose(steps))
    dataset.targets = corrupt_labels(dataset.targets, fraction)
    return dataset


def train(activation: str, fraction: float, epochs: int, device: torch.device) -> CifarResNet18:
    torch.manual_seed(SEED)
    loader = make_loader(load_cifar10(fraction, augment=True), 128, shuffle=True)
    model = CifarResNet18(activation=activation).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)
    for _ in range(epochs):
        train_epoch(model, loader, optimizer, device, amp_dtype=torch.bfloat16)
        scheduler.step()
    return model


@torch.no_grad()
def noise_sweep(model: CifarResNet18, fraction: float, device: torch.device) -> list[dict[str, float]]:
    loader = make_loader(load_cifar10(fraction, augment=False), 256)
    permutation = torch.randperm(50_000, generator=torch.Generator().manual_seed(SEED)).to(device)
    query, ref = permutation[:NUM_QUERIES], permutation[NUM_QUERIES:]
    clean = [parameter.clone() for parameter in model.parameters()]

    def measure() -> tuple[float, float]:
        features, predictions, labels = extract(model, loader, device)
        decoded = knn_predict(features[ref], labels[ref], features[query], [KNN_K], num_classes=10)[KNN_K]
        return 1.0 - error_rate(decoded, labels[query]), 1.0 - error_rate(predictions, labels)

    def record(sigma: float, draws: list[tuple[float, float]]) -> dict[str, float]:
        knn_accuracy, network_accuracy = np.mean(draws, axis=0).tolist()
        print(f"sigma={sigma:g}  k-NN {knn_accuracy:.3f}  network {network_accuracy:.3f}", flush=True)
        return {"sigma": sigma, "knn_accuracy": knn_accuracy, "network_accuracy": network_accuracy}

    torch.manual_seed(SEED)
    curve = [record(0.0, [measure()])]
    for sigma in SIGMAS:
        draws = []
        for _ in range(NOISE_DRAWS):
            # Batch-norm statistics are buffers, not parameters, and stay untouched.
            for parameter, value in zip(model.parameters(), clean, strict=True):
                parameter.copy_(value + sigma * torch.randn_like(value))
            draws.append(measure())
        curve.append(record(sigma, draws))
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", default="", help="comma-separated GPU ids, one network per GPU")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--run", choices=NETWORKS, help="execute one network in this process")
    args = parser.parse_args()
    run_dir = args.out / "figure4"

    if args.run:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        activation, fraction = NETWORKS[args.run]
        checkpoint = run_dir / f"{args.run}.pt"
        if checkpoint.exists():
            model = CifarResNet18(activation=activation).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
        else:
            model = train(activation, fraction, args.epochs, device)
            run_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint)
        curve = noise_sweep(model, fraction, device)
        result = {"network": args.run, "activation": activation, "label_corruption": fraction, "curve": curve}
        write_json(run_dir / f"{args.run}.json", result)
        return

    jobs = {
        name: [__file__, "--epochs", str(args.epochs), "--out", str(args.out), "--run", name]
        for name in NETWORKS
        if not (run_dir / f"{name}.json").exists()
    }
    run_jobs(jobs, parse_gpus(args.gpus))
    write_json(args.out / "figure4.json", [read_json(run_dir / f"{name}.json") for name in NETWORKS])


if __name__ == "__main__":
    main()
