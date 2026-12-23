"""Models, configs and data corruption agree with the stored results."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

import cross_fit
import repulsion
import weight_noise
import width_sweep
from repbound.data import DATASETS
from repbound.models import CifarResNet18
from repbound.training import extract, read_json

ROOT = Path(__file__).parents[1]


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text())


@pytest.mark.parametrize("name", ["table2_table3", "figure1b"])
def test_configs_describe_the_stored_runs(name):
    """The configs expand to exactly the settings stored with the reported runs."""
    keys = ("family", "dataset", "activation", "n", "seed", "recipe", "certificate")
    stored = [{key: run[key] for key in keys} for run in read_json(ROOT / "results" / f"{name}.json")]
    expanded = list(cross_fit.expand_config(load_config(name)).values())
    assert len(expanded) == len(stored)
    assert all(run in stored for run in expanded)


def test_figure3_config_describes_the_stored_runs():
    config = load_config("figure3")
    config.pop("activations")
    for run in read_json(ROOT / "results" / "figure3.json"):
        assert run["config"] == config


@pytest.mark.parametrize(
    "family, dataset, dim",
    [("ffnn", "mnist", 1024), ("resnet18", "cifar10", 512), ("resnet50", "cifar10", 2048),
     ("vit", "mnist", 256), ("vit", "cifar100", 384)],
)  # fmt: skip
def test_representation_is_the_input_of_the_readout(family, dataset, dim):
    run = {"family": family, "dataset": dataset, "activation": "silu"}
    run["recipe"] = load_config("table2_table3")["recipes"][family][dataset]
    info = DATASETS[dataset]
    model = cross_fit.build_model(run)
    images = torch.randn(4, info.in_channels, info.image_size, info.image_size)
    loader = DataLoader(TensorDataset(images, torch.arange(4)), batch_size=2)
    features, predictions, labels = extract(model, loader, torch.device("cpu"))
    assert features.shape == (4, dim)
    assert torch.equal(model.readout(features).argmax(dim=1), predictions)
    assert torch.equal(labels, torch.arange(4))


def test_width_sweep_parameter_counts():
    expected = {r["channels"]: r["num_params"] for r in read_json(ROOT / "results" / "figure2.json")}
    for channels, count in expected.items():
        assert sum(p.numel() for p in CifarResNet18(width=channels).parameters()) == count


def test_repulsion_loss_is_the_mean_over_same_class_pairs():
    hidden = [torch.randn(6, 3), torch.randn(6, 5)]
    labels = torch.tensor([0, 0, 1, 1, 1, 2])
    h = torch.nn.functional.normalize(torch.cat(hidden, dim=1))
    pairs = [(i, j) for i in range(6) for j in range(6) if i != j and labels[i] == labels[j]]
    expected = sum((h[i] @ h[j]) ** 2 for i, j in pairs) / len(pairs)
    assert repulsion.repulsion_loss(hidden, labels) == pytest.approx(expected.item(), rel=1e-5)


def test_repulsion_ramp():
    config = load_config("figure3")
    weights = [repulsion.repulsion_weight(epoch, config) for epoch in (1, 5, 255, 505, 5000)]
    assert weights == [0.0, 0.0, 1250.0, 2500.0, 2500.0]


def test_label_corruption():
    labels = np.random.RandomState(0).randint(0, 10, 10_000).tolist()
    corrupted = weight_noise.corrupt_labels(labels, 0.2)
    assert sum(a != b for a, b in zip(labels, corrupted)) == 2000  # always a different class
    noisy = width_sweep.add_label_noise(labels, 0.2, seed=42)
    # Drawn from all ten classes, so about a tenth of the selected labels keep their value.
    assert sum(a != b for a, b in zip(labels, noisy)) == pytest.approx(1800, abs=150)
