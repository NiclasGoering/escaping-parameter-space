"""Destroying local class geometry while keeping training accuracy (Figure 3).

Trains a six-layer FFNN on SVHN with cross-entropy plus lambda * L_rep, where L_rep (Eq. 8) pushes
the hidden representations of same-class examples apart. Over training, records

* training and test accuracy of the network;
* the "Q1" curve: test accuracy of a k-NN classifier on the sign code of the last hidden layer
  (which units are active), with 20,000 training images as the reference set.

    python experiments/repulsion.py configs/figure3.yaml --gpus 0,1,2,3

Finished runs are skipped on restart. All results are merged into outputs/figure3.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import Subset
from torchvision import datasets, transforms

from repbound.data import DATA_ROOT, make_loader
from repbound.jobs import parse_gpus, run_jobs
from repbound.knn import knn_predict, sign_code
from repbound.models import FFNN
from repbound.training import (
    error_rate,
    evaluate_accuracy,
    extract,
    read_json,
    seed_everything,
    train_epoch,
    write_json,
)


def repulsion_loss(hidden: list[torch.Tensor], labels: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L_rep: mean squared cosine similarity over all ordered same-class pairs of a batch.

    The activations of all hidden layers are concatenated and then normalised to unit length.
    """
    h = torch.cat(hidden, dim=1)
    h = h / (h.norm(dim=1, keepdim=True) + eps)
    total = h.new_tensor(0.0)
    num_pairs = 0
    for label in labels.unique():
        members = h[labels == label]
        similarity = (members @ members.T).square()
        total = total + (similarity.sum() - similarity.diagonal().sum())
        num_pairs += len(members) * (len(members) - 1)
    return total / max(num_pairs, 1)


def repulsion_weight(epoch: int, config: dict[str, Any]) -> float:
    """lambda at a given epoch: zero, then a linear ramp, then constant."""
    progress = (epoch - config["ramp_start"]) / config["ramp_epochs"]
    return config["repulsion_weight"] * min(max(progress, 0.0), 1.0)


def run_one(activation: str, config: dict[str, Any], device: torch.device) -> dict[str, Any]:
    seed_everything(config["seed"])
    to_tensor = transforms.ToTensor()  # raw pixels in [0, 1]: no normalisation, no augmentation
    train_set = datasets.SVHN(DATA_ROOT, split="train", download=True, transform=to_tensor)
    test_set = datasets.SVHN(DATA_ROOT, split="test", download=True, transform=to_tensor)
    train_loader = make_loader(train_set, config["batch_size"], shuffle=True)
    clean_loader = make_loader(train_set, config["batch_size"])
    test_loader = make_loader(test_set, config["batch_size"])

    # Fixed reference set of the k-NN curve.
    rng = np.random.default_rng(config["seed"] + 3000)
    reference = np.sort(rng.choice(len(train_set), size=config["knn_reference_size"], replace=False))
    reference_loader = make_loader(Subset(train_set, reference.tolist()), config["batch_size"])

    model = FFNN(3 * 32 * 32, config["width"], config["depth"], activation, num_classes=10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    history = []
    for epoch in range(1, config["epochs"] + 1):
        weight = repulsion_weight(epoch, config)

        def loss_fn(net: FFNN, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            logits, hidden = net.forward_with_hidden(x)
            return F.cross_entropy(logits, y) + weight * repulsion_loss(hidden, y)

        train_epoch(
            model, train_loader, optimizer, device, loss_fn=loss_fn, amp_dtype=torch.float16, scaler=scaler
        )
        scheduler.step()

        always = epoch <= config["dense_until"] or epoch == config["epochs"]
        if not (always or epoch % config["eval_every"] == 0):
            continue
        record = {
            "epoch": epoch,
            "train_accuracy": evaluate_accuracy(model, clean_loader, device),
            "test_accuracy": evaluate_accuracy(model, test_loader, device),
        }
        if always or epoch % config["knn_every"] == 0:
            ref_features, _, ref_labels = extract(model, reference_loader, device)
            features, _, labels = extract(model, test_loader, device)
            k = config["knn_k"]
            decoded = knn_predict(sign_code(ref_features), ref_labels, sign_code(features), [k], num_classes=10)
            record["knn_accuracy"] = 1.0 - error_rate(decoded[k], labels)
        history.append(record)
        print(activation, record, flush=True)
    return {"activation": activation, "config": config, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", default="", help="comma-separated GPU ids, one run per GPU")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--run", metavar="ACTIVATION", help="execute one run in this process")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    def path(activation: str) -> Path:
        return args.out / args.config.stem / f"{activation}.json"

    if args.run:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        write_json(path(args.run), run_one(args.run, config, device))
        return

    activations = config["activations"]
    jobs = {
        activation: [__file__, str(args.config), "--out", str(args.out), "--run", activation]
        for activation in activations
        if not path(activation).exists()
    }
    run_jobs(jobs, parse_gpus(args.gpus))
    write_json(args.out / f"{args.config.stem}.json", [read_json(path(activation)) for activation in activations])


if __name__ == "__main__":
    main()
