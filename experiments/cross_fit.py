"""Cross-fit certificate of a trained network (Tables 2 and 3, Figure 1b).

For each configuration:

1. train the network to be certified on all n points;
2. split the n points into J folds; for each fold j, train the same recipe on the other folds;
3. on the held-out fold, measure the error of the k-NN decoder built on the fold model's
   representation (Q1) and its disagreement with the fold model (Q2);
4. on unlabelled inputs, measure how often fold model and full model disagree (Q3);
5. turn the three rates into a bound (Theorem 2.6) and keep the best fold and k.

The unlabelled inputs are the test images. Their labels are used only to report the test error.

    python experiments/cross_fit.py configs/table2_table3.yaml --gpus 0,1,2,3
    python experiments/cross_fit.py configs/figure1b.yaml --gpus 0

Finished runs are skipped on restart. All results are merged into outputs/<config name>.json.
"""

from __future__ import annotations

import argparse
import itertools
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from repbound.bounds import cross_fit_bound, make_folds
from repbound.data import DATASETS, load_dataset, make_loader
from repbound.jobs import parse_gpus, run_jobs
from repbound.knn import knn_predict
from repbound.models import FFNN, TorchvisionResNet, VisionTransformer
from repbound.training import (
    error_rate,
    evaluate_accuracy,
    extract,
    read_json,
    seed_everything,
    train_epoch,
    write_json,
)

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
FULL_TRAIN_SIZE = {"mnist": 60_000, "cifar10": 50_000, "cifar100": 50_000}


def expand_config(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """List all runs of a sweep as {run name: settings}."""
    sweep = config["sweep"]
    runs = {}
    for family, dataset, size, seed, activation in itertools.product(
        sweep["families"], sweep["datasets"], sweep["train_sizes"], sweep["seeds"], sweep["activations"]
    ):
        n = FULL_TRAIN_SIZE[dataset] if size == "full" else size
        runs[f"{family}_{dataset}_{n}_{activation}_seed{seed}"] = {
            "family": family,
            "dataset": dataset,
            "activation": activation,
            "n": n,
            "seed": seed,
            "recipe": config["recipes"][family][dataset],
            "certificate": config["certificate"],
        }
    return runs


def build_model(run: dict[str, Any]) -> nn.Module:
    info = DATASETS[run["dataset"]]
    recipe, activation = run["recipe"], run["activation"]
    if run["family"] == "ffnn":
        input_dim = info.in_channels * info.image_size**2
        return FFNN(input_dim, recipe["width"], recipe["depth"], activation, info.num_classes)
    if run["family"] == "vit":
        shape = {key: recipe[key] for key in ("patch_size", "embed_dim", "depth", "heads", "mlp_ratio", "dropout")}
        return VisionTransformer(info.image_size, info.in_channels, info.num_classes, activation, **shape)
    return TorchvisionResNet(run["family"], info.in_channels, activation, info.num_classes)


def fit(
    run: dict[str, Any], train_loader: DataLoader, clean_loader: DataLoader, device: torch.device
) -> tuple[nn.Module, dict[str, float]]:
    """Train one network. Stops early once accuracy on the clean training images is 100 %."""
    recipe = run["recipe"]
    model = build_model(run).to(device)
    if recipe["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    else:
        optimizer = torch.optim.SGD(
            model.parameters(), lr=recipe["lr"], momentum=0.9, weight_decay=recipe["weight_decay"], nesterov=True
        )

    warmup, max_epochs = recipe["warmup_epochs"], recipe["max_epochs"]
    floor = recipe["min_lr"] / recipe["lr"]

    def lr_factor(epoch: int) -> float:
        """Linear warmup, then cosine decay to min_lr; updated once per epoch."""
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = min((epoch - warmup + 1) / (max_epochs - warmup), 1.0)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    for epoch in range(1, max_epochs + 1):
        train_epoch(model, train_loader, optimizer, device, amp_dtype=torch.float16, scaler=scaler)
        scheduler.step()
        train_accuracy = evaluate_accuracy(model, clean_loader, device)
        if train_accuracy >= 1.0:
            break
    return model, {"train_accuracy": train_accuracy, "epochs": epoch}


def certify(run: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Train the full model and all fold models, and evaluate the certificate."""
    start = time.time()
    certificate = run["certificate"]
    num_classes = DATASETS[run["dataset"]].num_classes
    seed_everything(run["seed"])

    # Two views of the same training images: one with augmentation, one without.
    augment = run["family"] != "ffnn" and run["dataset"] != "mnist"
    augmented = load_dataset(run["dataset"], train=True, augment=augment)
    clean = load_dataset(run["dataset"], train=True)
    test_set = load_dataset(run["dataset"], train=False)

    # The run's training sample: n points drawn uniformly without replacement.
    generator = torch.Generator().manual_seed(run["seed"])
    sample = torch.randperm(len(clean), generator=generator)[: run["n"]]
    test_loader = make_loader(test_set, EVAL_BATCH_SIZE)

    def fit_on(indices: torch.Tensor) -> tuple[nn.Module, dict[str, float], DataLoader]:
        """Train on a subset. Full and fold models use the same training seed."""
        seed_everything(run["seed"])
        train_loader = make_loader(Subset(augmented, indices.tolist()), BATCH_SIZE, shuffle=True)
        clean_loader = make_loader(Subset(clean, indices.tolist()), EVAL_BATCH_SIZE)
        model, stats = fit(run, train_loader, clean_loader, device)
        return model, stats, clean_loader

    full_model, full_stats, _ = fit_on(sample)
    _, full_test_predictions, test_labels = extract(full_model, test_loader, device)
    test_error = error_rate(full_test_predictions, test_labels)
    del full_model
    print(f"full model: train acc {full_stats['train_accuracy']:.4f}, test error {test_error:.4f}", flush=True)

    folds = []
    for j, held_out in enumerate(make_folds(run["n"], certificate["num_folds"], certificate["fold_seed"])):
        is_complement = torch.ones(run["n"], dtype=torch.bool)
        is_complement[torch.from_numpy(held_out)] = False
        fold_model, fold_stats, complement_loader = fit_on(sample[is_complement])

        # Q1 and Q2 on the held-out fold, with the other folds as the decoder's reference set.
        ref_features, _, ref_labels = extract(fold_model, complement_loader, device)
        fold_loader = make_loader(Subset(clean, sample[torch.from_numpy(held_out)].tolist()), EVAL_BATCH_SIZE)
        fold_features, fold_predictions, fold_labels = extract(fold_model, fold_loader, device)
        decoded = knn_predict(ref_features, ref_labels, fold_features, certificate["k_grid"], num_classes)

        # Q3 on the unlabelled inputs.
        _, test_predictions, _ = extract(fold_model, test_loader, device)
        instability = error_rate(test_predictions, full_test_predictions)
        del fold_model

        per_k = []
        for k, decoder_predictions in decoded.items():
            decoder_error = error_rate(decoder_predictions, fold_labels)
            disagreement = error_rate(decoder_predictions, fold_predictions)
            bound = cross_fit_bound(
                decoder_error,
                disagreement,
                instability,
                n_fold=len(held_out),
                n_unlabelled=len(test_set),
                num_k=len(certificate["k_grid"]),
                num_folds=certificate["num_folds"],
                delta=certificate["delta"],
                delta_prime=certificate["delta_prime"],
            )
            per_k.append(
                {
                    "k": k,
                    "decoder_error": decoder_error,
                    "disagreement": disagreement,
                    "bound": bound.total,
                    "q1": bound.q1,
                    "q2": bound.q2,
                    "q3": bound.q3,
                }
            )
        folds.append(
            {
                "fold": j,
                "n_fold": len(held_out),
                "n_unlabelled": len(test_set),
                "train_accuracy": fold_stats["train_accuracy"],
                "epochs": fold_stats["epochs"],
                "instability": instability,
                "per_k": per_k,
            }
        )
        print(f"fold {j}: best bound {min(row['bound'] for row in per_k):.4f}", flush=True)

    best_fold, best = min(
        ((fold, row) for fold in folds for row in fold["per_k"]), key=lambda pair: pair[1]["bound"]
    )
    return {
        **run,
        "train_accuracy": full_stats["train_accuracy"],
        "epochs": full_stats["epochs"],
        "test_error": test_error,
        "best": {"fold": best_fold["fold"], **best},
        "folds": folds,
        "minutes": (time.time() - start) / 60.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", default="", help="comma-separated GPU ids, one run per GPU")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--run", help="execute only this run, in this process (used by the launcher)")
    args = parser.parse_args()

    runs = expand_config(yaml.safe_load(args.config.read_text()))
    run_dir = args.out / args.config.stem

    if args.run:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        write_json(run_dir / f"{args.run}.json", certify(runs[args.run], device))
        return

    jobs = {
        name: [__file__, str(args.config), "--out", str(args.out), "--run", name]
        for name in runs
        if not (run_dir / f"{name}.json").exists()
    }
    run_jobs(jobs, parse_gpus(args.gpus))
    write_json(args.out / f"{args.config.stem}.json", [read_json(run_dir / f"{name}.json") for name in runs])


if __name__ == "__main__":
    main()
