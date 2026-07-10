"""Data generator: determinism + latent signal presence."""

import numpy as np
import torch

from twotower.data import generate_dataset


def test_determinism():
    a = generate_dataset(num_users=50, num_items=60, seed=123)
    b = generate_dataset(num_users=50, num_items=60, seed=123)
    assert torch.equal(a.train_pairs, b.train_pairs)
    assert torch.equal(a.val_pairs, b.val_pairs)
    assert np.array_equal(a.user_latent, b.user_latent)


def test_different_seed_differs():
    a = generate_dataset(num_users=50, num_items=60, seed=1)
    b = generate_dataset(num_users=50, num_items=60, seed=2)
    assert not np.array_equal(a.user_latent, b.user_latent)


def test_shapes_and_split():
    ds = generate_dataset(num_users=40, num_items=50, seed=0)
    assert ds.user_feats.shape[0] == 40
    assert ds.item_feats.shape[0] == 50
    assert ds.train_pairs.shape[1] == 2
    assert ds.val_pairs.shape[1] == 2
    # no user/item id out of range
    assert int(ds.train_pairs[:, 0].max()) < 40
    assert int(ds.train_pairs[:, 1].max()) < 50


def test_train_val_disjoint_per_user():
    ds = generate_dataset(num_users=40, num_items=50, seed=0)
    train_by_user: dict[int, set[int]] = {}
    for u, i in ds.train_pairs.tolist():
        train_by_user.setdefault(u, set()).add(i)
    for u, val_items in ds.val_user_pos.items():
        assert train_by_user.get(u, set()).isdisjoint(val_items)


def test_positives_correlate_with_affinity():
    ds = generate_dataset(num_users=200, num_items=300, seed=7)
    # affinity of observed positive pairs should exceed that of random pairs
    pos_u = ds.train_pairs[:, 0].numpy()
    pos_i = ds.train_pairs[:, 1].numpy()
    pos_aff = ds.affinity(pos_u, pos_i).mean()

    rng = np.random.default_rng(0)
    ru = rng.integers(0, ds.num_users, size=len(pos_u))
    ri = rng.integers(0, ds.num_items, size=len(pos_u))
    rand_aff = ds.affinity(ru, ri).mean()

    assert pos_aff > rand_aff + 0.5
