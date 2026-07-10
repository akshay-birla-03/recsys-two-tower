"""Model shape / normalization and loss behavior tests."""

import torch

from twotower.data import generate_dataset
from twotower.losses import in_batch_softmax_loss
from twotower.model import TwoTower


def _tiny_model(ds, embed_dim=16):
    return TwoTower(
        num_users=ds.num_users,
        num_items=ds.num_items,
        num_user_numeric=ds.user_feats.shape[1],
        num_item_numeric=ds.item_feats.shape[1],
        embed_dim=embed_dim,
    )


def test_embedding_shapes():
    ds = generate_dataset(num_users=30, num_items=40, seed=0)
    model = _tiny_model(ds, embed_dim=16)
    ids = torch.arange(5)
    u = model.embed_users(ids, ds.user_feats[ids])
    v = model.embed_items(ids, ds.item_feats[ids])
    assert u.shape == (5, 16)
    assert v.shape == (5, 16)


def test_l2_normalized_outputs():
    ds = generate_dataset(num_users=30, num_items=40, seed=0)
    model = _tiny_model(ds)
    ids = torch.arange(10)
    u = model.embed_users(ids, ds.user_feats[ids])
    norms = u.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_score_is_dot_product():
    ds = generate_dataset(num_users=30, num_items=40, seed=0)
    model = _tiny_model(ds)
    ids = torch.arange(4)
    u = model.embed_users(ids, ds.user_feats[ids])
    v = model.embed_items(ids, ds.item_feats[ids])
    manual = (u * v).sum(-1)
    scored = model.score(ids, ds.user_feats[ids], ids, ds.item_feats[ids])
    assert torch.allclose(manual, scored, atol=1e-6)


def test_score_in_valid_cosine_range():
    ds = generate_dataset(num_users=30, num_items=40, seed=0)
    model = _tiny_model(ds)
    ids = torch.arange(20)
    s = model.score(ids, ds.user_feats[ids], ids, ds.item_feats[ids])
    assert torch.all(s <= 1.0 + 1e-5)
    assert torch.all(s >= -1.0 - 1e-5)


def test_loss_positive_and_perfect_case():
    # When user_emb == item_emb and identical rows are distinct, aligned pairs
    # are the argmax, so loss is small; random gives larger loss.
    torch.manual_seed(0)
    emb = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    aligned = in_batch_softmax_loss(emb, emb, temperature=0.05)
    shuffled = in_batch_softmax_loss(emb, emb[torch.randperm(8)], temperature=0.05)
    assert aligned < shuffled


def test_loss_decreases_on_tiny_batch():
    ds = generate_dataset(num_users=60, num_items=80, seed=1)
    model = _tiny_model(ds, embed_dim=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    pairs = ds.train_pairs[:64]
    u_ids, i_ids = pairs[:, 0], pairs[:, 1]

    losses = []
    for _ in range(30):
        u = model.embed_users(u_ids, ds.user_feats[u_ids])
        v = model.embed_items(i_ids, ds.item_feats[i_ids])
        loss = in_batch_softmax_loss(u, v, temperature=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] - 0.1
