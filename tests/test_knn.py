"""The k-NN decoder against a direct implementation, including its tie-breaking rules."""

import torch

from repbound.knn import knn_predict, majority_vote, nearest_labels, sign_code


def brute_force_labels(ref, ref_labels, query, k):
    distances = torch.cdist(query.double(), ref.double())
    order = torch.sort(distances, dim=1, stable=True).indices[:, :k]
    return ref_labels[order]


def test_matches_brute_force_for_any_block_size():
    generator = torch.Generator().manual_seed(0)
    ref, query = torch.randn(300, 8, generator=generator), torch.randn(70, 8, generator=generator)
    labels = torch.randint(0, 5, (300,), generator=generator)
    expected = brute_force_labels(ref, labels, query, 21)
    for block in (7, 64, 1000):
        assert torch.equal(nearest_labels(ref, labels, query, 21, query_chunk=16, ref_block=block), expected)


def test_every_k_uses_its_own_nearest_neighbours():
    generator = torch.Generator().manual_seed(1)
    ref, query = torch.randn(200, 4, generator=generator), torch.randn(50, 4, generator=generator)
    labels = torch.randint(0, 3, (200,), generator=generator)
    grid = knn_predict(ref, labels, query, (1, 3, 21), num_classes=3)
    for k, predictions in grid.items():
        assert torch.equal(predictions, knn_predict(ref, labels, query, [k], num_classes=3)[k])


def test_equidistant_neighbours_are_ordered_by_reference_index():
    ref = torch.zeros(10, 3)  # every reference point is equally close
    labels = torch.arange(10)
    for block in (1, 3, 10):
        neighbours = nearest_labels(ref, labels, torch.ones(2, 3), k=4, ref_block=block)
        assert torch.equal(neighbours, torch.tensor([[0, 1, 2, 3]] * 2))


def test_vote_ties_go_to_the_lowest_class():
    assert majority_vote(torch.tensor([[2, 1, 1, 2], [0, 3, 3, 0]]), num_classes=4).tolist() == [1, 0]


def test_distance_between_sign_codes_is_hamming():
    code = sign_code(torch.tensor([[0.5, -1.0, 0.0, 2.0], [0.1, 3.0, 1.0, -2.0]]))
    assert code.tolist() == [[1, -1, -1, 1], [1, 1, 1, -1]]
    assert (code[0] - code[1]).square().sum() == 4 * (code[0] != code[1]).sum()
