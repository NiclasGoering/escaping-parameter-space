"""Print Tables 1, 2 and 3 from saved results.

    python plots/make_tables.py                      # the paper's results
    python plots/make_tables.py --results outputs    # your own runs
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from repbound.training import read_json

MODEL_NAMES = {
    "dinov2_vitl14": "DINOv2-L/14",
    "dinov2_vitg14": "DINOv2-g/14",
    "dinov2_vitb14": "DINOv2-B/14",
    "vit_b_16": "ViT-B/16",
    "vit_l_16": "ViT-L/16",
    "wide_resnet50_2": "WRN-50-2",
    "resnet50": "ResNet-50",
    "resnet18": "ResNet-18",
    "resnet18_random": "ResNet-18 (random)",
}
FAMILY_NAMES = {"ffnn": "FFNN", "resnet18": "ResNet-18", "resnet50": "ResNet-50", "vit": "ViT"}
ACTIVATION_NAMES = {"relu": "ReLU", "silu": "SiLU"}


def table1(results: list[dict]) -> None:
    """Decoder error, bound and gap (in percent) of each frozen representation."""
    datasets = ("cifar10", "cifar100", "imagenet", "imagenetv2")
    best = {(r["model"], r["dataset"]): r["best"] for r in results}
    print("Table 1: transfer certificates (error / bound / gap, %)")
    print(f"{'':20s}" + "".join(f"{name:>22s}" for name in datasets))
    for model, label in MODEL_NAMES.items():
        cells = []
        for dataset in datasets:
            row = best.get((model, dataset))
            if row is None:
                cells.append("-")
            else:
                # The gap is the difference of the rounded entries, as printed in the paper.
                error, bound = round(100 * row["error"], 1), round(100 * row["bound"], 1)
                cells.append(f"{error:.1f} / {bound:.1f} / {bound - error:.1f}")
        print(f"{label:20s}" + "".join(f"{cell:>22s}" for cell in cells))


def table2_and_3(results: list[dict]) -> None:
    """Test error, bound and gap of trained networks, mean +- standard deviation over seeds."""
    groups = defaultdict(list)
    for r in results:
        error, bound = 100 * r["test_error"], 100 * r["best"]["bound"]
        groups[r["family"], r["activation"], r["dataset"]].append((error, bound, bound - error))

    def cell(values: list[float]) -> str:
        return f"{mean(values):5.1f} ±{stdev(values) if len(values) > 1 else 0.0:4.1f}"

    datasets = ("mnist", "cifar10", "cifar100")
    print("\nTables 2 and 3: cross-fit certificates (test error, bound, gap; %)")
    print(f"{'':18s}" + "".join(f"{name:^37s}" for name in datasets))
    for family, family_name in FAMILY_NAMES.items():
        for activation, activation_name in ACTIVATION_NAMES.items():
            line = f"{f'{family_name} ({activation_name})':18s}"
            for dataset in datasets:
                runs = groups.get((family, activation, dataset))
                text = " ".join(cell([run[i] for run in runs]) for i in range(3)) if runs else "-"
                line += f"{text:^37s}"
            print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    for name, show in (("table1", table1), ("table2_table3", table2_and_3)):
        path = args.results / f"{name}.json"
        if path.exists():
            show(read_json(path))
        else:
            print(f"{path} not found, skipped")


if __name__ == "__main__":
    main()
