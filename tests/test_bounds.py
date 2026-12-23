"""The bound formulas, checked on their own and against every certificate in results/."""

from pathlib import Path

import numpy as np
import pytest

from repbound.bounds import cross_fit_bound, kl_bernoulli, kl_inverse_upper, make_folds, transfer_bound
from repbound.training import read_json

RESULTS = Path(__file__).parents[1] / "results"


@pytest.mark.parametrize("q", [0.0, 0.01, 0.3, 0.9])
@pytest.mark.parametrize("c", [1e-4, 1e-2, 0.5])
def test_kl_inverse_solves_its_equation(q, c):
    p = kl_inverse_upper(q, c)
    assert p > q
    assert kl_bernoulli(q, p) == pytest.approx(c, rel=1e-3)


def test_kl_inverse_edge_cases():
    assert kl_inverse_upper(0.2, 0.0) == 0.2
    assert kl_inverse_upper(1.0, 0.1) == pytest.approx(1.0)


def test_folds_partition_the_sample():
    folds = make_folds(1003, 5, seed=42)
    assert [len(fold) for fold in folds] == [201, 201, 201, 200, 200]
    assert sorted(np.concatenate(folds)) == list(range(1003))


def test_table1_certificates():
    for result in read_json(RESULTS / "table1.json"):
        for row in result["per_k"]:
            bound = transfer_bound(row["error"], result["n_eval"], num_k=7, delta=0.05)
            assert bound == pytest.approx(row["bound"], abs=1e-9)
        assert result["best"]["bound"] == min(row["bound"] for row in result["per_k"])


@pytest.mark.parametrize("name", ["table2_table3", "figure1b"])
def test_cross_fit_certificates(name):
    for run in read_json(RESULTS / f"{name}.json"):
        certificate = run["certificate"]
        for fold in run["folds"]:
            for row in fold["per_k"]:
                bound = cross_fit_bound(
                    row["decoder_error"],
                    row["disagreement"],
                    fold["instability"],
                    n_fold=fold["n_fold"],
                    n_unlabelled=fold["n_unlabelled"],
                    num_k=len(certificate["k_grid"]),
                    num_folds=certificate["num_folds"],
                    delta=certificate["delta"],
                    delta_prime=certificate["delta_prime"],
                )
                stored = (row["bound"], row["q1"], row["q2"], row["q3"])
                assert tuple(bound) == pytest.approx(stored, abs=1e-9)
        assert run["best"]["bound"] == min(row["bound"] for fold in run["folds"] for row in fold["per_k"])
