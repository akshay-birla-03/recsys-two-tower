"""Hand-computed ranking metric tests."""

import math

from twotower.metrics import (
    average_precision_at_k,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


def test_recall_at_k_basic():
    ranked = [1, 2, 3, 4, 5]
    relevant = {2, 4, 9}
    # top-3 = [1,2,3]; hits {2}; recall = 1/3
    assert recall_at_k(ranked, relevant, 3) == 1 / 3
    # top-5 hits {2,4}; recall = 2/3
    assert recall_at_k(ranked, relevant, 5) == 2 / 3


def test_recall_perfect_and_empty():
    assert recall_at_k([1, 2, 3], {1, 2, 3}, 3) == 1.0
    assert recall_at_k([1, 2, 3], set(), 3) == 0.0


def test_precision_at_k_basic():
    ranked = [1, 2, 3, 4]
    relevant = {2, 4}
    # top-4 has 2 hits -> 2/4
    assert precision_at_k(ranked, relevant, 4) == 0.5
    # top-2 = [1,2] -> 1 hit -> 1/2
    assert precision_at_k(ranked, relevant, 2) == 0.5


def test_ndcg_perfect_ranking():
    ranked = [1, 2, 3]
    relevant = {1, 2, 3}
    assert ndcg_at_k(ranked, relevant, 3) == 1.0


def test_ndcg_known_value():
    # one relevant item at rank 2 (index 1); DCG = 1/log2(3)
    ranked = [9, 1, 8]
    relevant = {1}
    dcg = 1.0 / math.log2(3)
    idcg = 1.0 / math.log2(2)  # ideal: relevant at rank 1
    assert math.isclose(ndcg_at_k(ranked, relevant, 3), dcg / idcg)


def test_ndcg_order_matters():
    good = ndcg_at_k([1, 9, 8], {1}, 3)
    bad = ndcg_at_k([9, 8, 1], {1}, 3)
    assert good > bad


def test_average_precision_known():
    # relevant at ranks 1 and 3: AP = (1/1 + 2/3) / 2
    ranked = [1, 9, 2, 8]
    relevant = {1, 2}
    expected = (1.0 + 2.0 / 3.0) / 2
    assert math.isclose(average_precision_at_k(ranked, relevant, 4), expected)


def test_map_at_k_average():
    lists = [[1, 2, 3], [3, 2, 1]]
    rels = [{1}, {1}]
    # first: AP=1.0 ; second: relevant at rank3 -> AP=1/3
    expected = (1.0 + 1.0 / 3.0) / 2
    assert math.isclose(map_at_k(lists, rels, 3), expected)


def test_precision_recall_monotonic_topk():
    ranked = list(range(10))
    relevant = {0, 1, 2}
    # recall never decreases as k grows
    r1 = recall_at_k(ranked, relevant, 1)
    r5 = recall_at_k(ranked, relevant, 5)
    assert r5 >= r1
