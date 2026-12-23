"""Transfer certificate of frozen pretrained representations (Table 1).

No network is trained. Each dataset is embedded once by a frozen backbone and split 80/20 into a
reference part, on which the k-NN decoder is built, and an evaluation part, on which its error is
measured and bounded. The certified object is the decoder.

    python experiments/transfer.py                                      # everything
    python experiments/transfer.py --models dinov2_vitl14 --datasets cifar10

The ImageNet validation set is streamed from the Hugging Face Hub (``pip install -e .[imagenet]``,
accept the terms of ILSVRC/imagenet-1k and log in). ImageNet-V2 is downloaded (about 1.2 GB).
Embeddings are cached in outputs/table1_embeddings.
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, IterableDataset
from torchvision import transforms

from repbound.bounds import K_GRID, transfer_bound
from repbound.data import DATA_ROOT, make_loader
from repbound.knn import knn_predict
from repbound.training import error_rate, read_json, write_json

DELTA = 0.05
REFERENCE_FRACTION = 0.8
SPLIT_SEED = 42
NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "imagenet": 1000, "imagenetv2": 1000}

TORCHVISION_MODELS = ("resnet18", "resnet50", "wide_resnet50_2", "vit_b_16", "vit_l_16")
DINOV2_MODELS = ("dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14")
MODELS = ("resnet18_random", *TORCHVISION_MODELS, *DINOV2_MODELS)

IMAGENETV2_URL = (
    "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
)


def load_backbone(name: str) -> tuple[nn.Module, transforms.Compose]:
    """A frozen network that maps an image to its representation, and its preprocessing."""
    preprocess = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    if name in DINOV2_MODELS:
        return torch.hub.load("facebookresearch/dinov2", name), preprocess

    if name == "resnet18_random":  # null control: same architecture, no training
        torch.manual_seed(SPLIT_SEED)
        model = torchvision.models.resnet18(weights=None)
    else:
        weights = torchvision.models.get_model_weights(name).DEFAULT
        model = torchvision.models.get_model(name, weights=weights)
        preprocess = weights.transforms()

    # Dropping the classification head leaves the pooled features (ResNets) or the class token (ViTs).
    if name.startswith("vit"):
        model.heads = nn.Identity()
    else:
        model.fc = nn.Identity()
    return model, preprocess


class ImageNetValidationStream(IterableDataset):
    """ILSVRC-2012 validation images, streamed so that nothing is stored on disk."""

    def __init__(self, transform) -> None:
        self.transform = transform

    def __iter__(self):
        from datasets import load_dataset

        for sample in load_dataset("ILSVRC/imagenet-1k", split="validation", streaming=True):
            yield self.transform(sample["image"].convert("RGB")), sample["label"]


class ImageNetV2(torchvision.datasets.ImageFolder):
    """ImageNet-V2, matched-frequency variant."""

    def __init__(self, transform) -> None:
        folder = Path(DATA_ROOT) / "imagenetv2-matched-frequency-format-val"
        if not folder.exists():
            archive = Path(DATA_ROOT) / "imagenetv2.tar.gz"
            archive.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(IMAGENETV2_URL, archive)
            with tarfile.open(archive) as tar:
                tar.extractall(DATA_ROOT, filter="data")
            archive.unlink()
        # Labels follow the alphabetical order of the folders ("0", "1", "10", ...), not the ImageNet
        # order. The decoder only compares labels within this dataset, so any fixed order will do.
        super().__init__(str(folder), transform=transform)


def target_loader(name: str, transform) -> DataLoader:
    if name == "imagenet":
        # A streamed dataset must be read by a single process, or images would be duplicated.
        return DataLoader(ImageNetValidationStream(transform), batch_size=128, num_workers=0)
    dataset: Dataset
    if name == "imagenetv2":
        dataset = ImageNetV2(transform)
    else:
        cls = {"cifar10": torchvision.datasets.CIFAR10, "cifar100": torchvision.datasets.CIFAR100}[name]
        dataset = cls(DATA_ROOT, train=True, download=True, transform=transform)
    return make_loader(dataset, 128)


@torch.no_grad()
def embed(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, torch.Tensor]:
    features, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        features.append(out.float().cpu())
        labels.append(y)
    return {"features": torch.cat(features), "labels": torch.cat(labels).long()}


def certify(embedding: dict[str, torch.Tensor], num_classes: int, device: torch.device) -> dict:
    """Split 80/20, decode the evaluation part for every k, and keep the best bound."""
    features = embedding["features"].to(device)
    labels = embedding["labels"].to(device)
    permutation = np.random.RandomState(SPLIT_SEED).permutation(len(features))
    n_ref = int(len(features) * REFERENCE_FRACTION)
    ref = torch.as_tensor(permutation[:n_ref], device=device)
    held_out = torch.as_tensor(permutation[n_ref:], device=device)

    decoded = knn_predict(features[ref], labels[ref], features[held_out], K_GRID, num_classes)
    per_k = []
    for k, predictions in decoded.items():
        error = error_rate(predictions, labels[held_out])
        per_k.append({"k": k, "error": error, "bound": transfer_bound(error, len(held_out), len(K_GRID), DELTA)})
    return {"n_ref": n_ref, "n_eval": len(held_out), "best": min(per_k, key=lambda row: row["bound"]), "per_k": per_k}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=list(NUM_CLASSES), default=list(NUM_CLASSES))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result_path = args.out / "table1.json"
    results = read_json(result_path) if result_path.exists() else []

    for model_name in args.models:
        backbone = None  # loaded only if an embedding is missing
        for dataset_name in args.datasets:
            cache = args.out / "table1_embeddings" / f"{model_name}_{dataset_name}.pt"
            if cache.exists():
                embedding = torch.load(cache)
            else:
                if backbone is None:
                    backbone, preprocess = load_backbone(model_name)
                    backbone.eval().to(device)
                embedding = embed(backbone, target_loader(dataset_name, preprocess), device)
                cache.parent.mkdir(parents=True, exist_ok=True)
                torch.save(embedding, cache)

            result = {"model": model_name, "dataset": dataset_name}
            result.update(certify(embedding, NUM_CLASSES[dataset_name], device))
            best = result["best"]
            print(
                f"{model_name:16s} {dataset_name:11s} error {100 * best['error']:5.1f}  "
                f"bound {100 * best['bound']:5.1f}  k={best['k']}",
                flush=True,
            )
            results = [r for r in results if (r["model"], r["dataset"]) != (model_name, dataset_name)] + [result]
            write_json(result_path, results)


if __name__ == "__main__":
    main()
