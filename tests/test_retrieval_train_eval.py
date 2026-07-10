"""Retrieval, training determinism, and end-to-end quality tests."""

import torch

from twotower.data import generate_dataset
from twotower.evaluate import evaluate_model
from twotower.model import TwoTower
from twotower.retrieval import ItemIndex, retrieve_for_users
from twotower.train import TrainConfig, train


def _small_dataset():
    return generate_dataset(num_users=250, num_items=300, seed=0)


def test_retrieval_returns_k_distinct_valid_items():
    ds = generate_dataset(num_users=40, num_items=60, seed=0)
    model = TwoTower(
        num_users=ds.num_users,
        num_items=ds.num_items,
        num_user_numeric=ds.user_feats.shape[1],
        num_item_numeric=ds.item_feats.shape[1],
        embed_dim=16,
    )
    all_ids = torch.arange(ds.num_items)
    index = ItemIndex.build(model, all_ids, ds.item_feats)
    user_ids = torch.arange(5)
    top = retrieve_for_users(model, index, user_ids, ds.user_feats[user_ids], k=10)
    assert top.shape == (5, 10)
    for row in top.tolist():
        assert len(set(row)) == 10  # distinct
        assert all(0 <= i < ds.num_items for i in row)


def test_index_scores_descending():
    ds = generate_dataset(num_users=40, num_items=60, seed=0)
    model = TwoTower(
        num_users=ds.num_users,
        num_items=ds.num_items,
        num_user_numeric=ds.user_feats.shape[1],
        num_item_numeric=ds.item_feats.shape[1],
        embed_dim=16,
    )
    index = ItemIndex.build(model, torch.arange(ds.num_items), ds.item_feats)
    with torch.no_grad():
        u = model.embed_users(torch.arange(3), ds.user_feats[torch.arange(3)])
    scores, _ = index.retrieve(u, 8)
    for row in scores:
        assert torch.all(row[:-1] >= row[1:] - 1e-6)


def test_training_deterministic():
    ds = _small_dataset()
    cfg = TrainConfig(epochs=2, seed=42)
    r1 = train(ds, cfg)
    r2 = train(ds, cfg)
    assert r1.history == r2.history


def test_training_loss_decreases():
    ds = _small_dataset()
    r = train(ds, TrainConfig(epochs=8, seed=0))
    assert r.history[-1] < r.history[0]


def test_quality_beats_baselines():
    ds = _small_dataset()
    r = train(ds, TrainConfig(epochs=10, seed=0))
    res = evaluate_model(r.model, ds, k=10, seed=0)

    # Beats popularity baseline.
    assert res.recall_at_k > res.popularity_recall_at_k
    # Clearly beats random (>= 2x the random rate).
    assert res.recall_at_k >= 2 * res.random_recall_at_k
    # Learned scores positively correlate with ground-truth latent affinity.
    assert res.affinity_correlation >= 0.3


def test_ndcg_reasonable():
    ds = _small_dataset()
    r = train(ds, TrainConfig(epochs=10, seed=0))
    res = evaluate_model(r.model, ds, k=10, seed=0)
    assert res.ndcg_at_k > 0.0
    assert 0.0 <= res.precision_at_k <= 1.0
