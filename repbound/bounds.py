"""The two certificates of the paper and the binary-KL inversion they rely on.

Notation follows the paper:

* Q1, ``R_hat``      error of the k-NN decoder on held-out labelled points
* Q2, ``D_hat``      disagreement between decoder and network on the same points
* Q3, ``Delta_hat``  disagreement between the fold model and the full model on unlabelled inputs
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

# Grid of neighbourhood sizes. Every certificate pays a union bound over it.
K_GRID = (1, 3, 5, 7, 11, 15, 21)


def kl_bernoulli(q: float, p: float) -> float:
    """Binary KL divergence kl(q || p), clipped so that it stays finite at q in {0, 1}."""
    if q <= 0.0:
        return -math.log(max(1.0 - p, 1e-15))
    if q >= 1.0:
        return -math.log(max(p, 1e-15))
    if p <= 0.0 or p >= 1.0:
        return math.inf
    return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))


def kl_inverse_upper(q: float, c: float, tol: float = 1e-9) -> float:
    """Upper inverse kl^{-1}_+(q, c) = sup{p in [q, 1] : kl(q || p) <= c}, by bisection."""
    if c <= 0.0:
        return q
    low, high = q, 1.0 - 1e-12
    for _ in range(100):
        mid = (low + high) / 2.0
        if kl_bernoulli(q, mid) <= c:
            low = mid
        else:
            high = mid
        if high - low < tol:
            break
    return low


def transfer_bound(error: float, n_eval: int, num_k: int, delta: float) -> float:
    """Transfer certificate (Table 1): bound on the error of the k-NN decoder itself.

    Valid when the feature map does not depend on the target data, so Q2 = Q3 = 0.
    """
    radius = (math.log(num_k / delta) + math.log(n_eval + 1)) / n_eval
    return min(kl_inverse_upper(error, radius), 1.0)


class CrossFitBound(NamedTuple):
    """The certificate and its three additive terms."""

    total: float
    q1: float
    q2: float
    q3: float


def cross_fit_bound(
    decoder_error: float,
    disagreement: float,
    instability: float,
    *,
    n_fold: int,
    n_unlabelled: int,
    num_k: int,
    num_folds: int,
    delta: float,
    delta_prime: float,
) -> CrossFitBound:
    """Cross-fit certificate (Theorem 2.6) for one fold j and one k.

    Bounds the test error of the network trained on all n points. It holds simultaneously for all
    folds and all k in the grid with probability at least 1 - delta - delta_prime, so the smallest
    value over (j, k) is still a valid certificate.
    """
    # 2 |K| J events share delta (decoder error and disagreement, for each k and each fold);
    # the J stability events share delta_prime.
    c_fold = (math.log(2.0 * num_k * num_folds / delta) + math.log(n_fold + 1.0)) / n_fold
    c_unlabelled = (math.log(num_folds / delta_prime) + math.log(n_unlabelled + 1.0)) / n_unlabelled

    q1 = kl_inverse_upper(decoder_error, c_fold)
    q2 = kl_inverse_upper(disagreement, c_fold)
    q3 = kl_inverse_upper(instability, c_unlabelled)
    return CrossFitBound(min(q1 + q2 + q3, 1.0), q1, q2, q3)


def make_folds(n: int, num_folds: int, seed: int) -> list[np.ndarray]:
    """Split range(n) into folds of (almost) equal size by one uniform random permutation."""
    permutation = np.random.RandomState(seed).permutation(n)
    return np.array_split(permutation, num_folds)
