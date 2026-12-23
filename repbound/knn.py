"""The parameter-free decoder: majority-vote k-nearest neighbours in l2 distance."""

from __future__ import annotations

from collections.abc import Iterable

import torch


@torch.no_grad()
def nearest_labels(
    ref_features: torch.Tensor,
    ref_labels: torch.Tensor,
    query_features: torch.Tensor,
    k: int,
    query_chunk: int = 512,
    ref_block: int = 8192,
) -> torch.Tensor:
    """Labels of the k nearest reference points of every query, nearest first.

    Distances are computed in float64 and sorted with a stable sort, so equidistant neighbours are
    ordered by reference index. The theorem needs a tie-breaking rule that is fixed in advance;
    ``torch.topk`` does not promise one. The reference set is scanned in blocks to bound memory.
    """
    device = ref_features.device
    ref = ref_features.double()
    query = query_features.to(device).double()
    ref_labels = ref_labels.to(device).long()
    ref_sq_norm = ref.square().sum(dim=1)
    k = min(k, len(ref))

    neighbours = torch.empty(len(query), k, dtype=torch.long, device=device)
    for q_start in range(0, len(query), query_chunk):
        q = query[q_start : q_start + query_chunk]
        q_sq_norm = q.square().sum(dim=1, keepdim=True)
        best_dist = torch.full((len(q), k), torch.inf, dtype=torch.float64, device=device)
        best_labels = torch.zeros((len(q), k), dtype=torch.long, device=device)

        for r_start in range(0, len(ref), ref_block):
            block = slice(r_start, r_start + ref_block)
            dist = q_sq_norm + ref_sq_norm[block] - 2.0 * (q @ ref[block].T)
            labels = ref_labels[block].expand(len(q), -1)
            # The running best comes first, so earlier reference indices keep winning ties.
            merged_dist = torch.cat([best_dist, dist], dim=1)
            merged_labels = torch.cat([best_labels, labels], dim=1)
            merged_dist, order = torch.sort(merged_dist, dim=1, stable=True)
            best_dist = merged_dist[:, :k]
            best_labels = merged_labels.gather(1, order[:, :k])

        neighbours[q_start : q_start + query_chunk] = best_labels
    return neighbours


def majority_vote(neighbour_labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Most frequent label in each row; the lowest class index wins ties."""
    votes = torch.zeros(len(neighbour_labels), num_classes, dtype=torch.int32, device=neighbour_labels.device)
    votes.scatter_add_(1, neighbour_labels, torch.ones_like(neighbour_labels, dtype=torch.int32))
    return votes.argmax(dim=1)


def knn_predict(
    ref_features: torch.Tensor,
    ref_labels: torch.Tensor,
    query_features: torch.Tensor,
    ks: Iterable[int],
    num_classes: int,
) -> dict[int, torch.Tensor]:
    """Decoder predictions for every k in ``ks``. One neighbour search serves the whole grid."""
    ks = list(ks)
    neighbours = nearest_labels(ref_features, ref_labels, query_features, max(ks))
    return {k: majority_vote(neighbours[:, :k], num_classes) for k in ks}


def sign_code(features: torch.Tensor) -> torch.Tensor:
    """Map activations to +1 (active) and -1 (inactive).

    For such codes the squared l2 distance is four times the Hamming distance, so ``knn_predict``
    on sign codes is Hamming k-NN.
    """
    return torch.where(features > 0, 1.0, -1.0)
