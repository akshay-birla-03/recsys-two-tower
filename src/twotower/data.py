"""Synthetic e-commerce / streaming interaction data with latent structure.

Users and items each get a hidden low-dimensional "taste"/"attribute" vector.
The probability that a user interacts positively with an item increases with the
dot-product affinity between their latent vectors, so a model that recovers this
structure will genuinely outperform popularity and random baselines.

Side features (categorical id + a few numeric features) are also produced so the
towers have something realistic to encode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class RecDataset:
    """Container for a synthetic recommender dataset.

    Attributes
    ----------
    num_users, num_items:
        Population sizes.
    train_pairs, val_pairs:
        ``(N, 2)`` int64 tensors of ``(user_id, item_id)`` positive interactions.
    user_feats, item_feats:
        ``(num_users, d)`` / ``(num_items, d)`` float32 numeric side-feature tables.
    user_latent, item_latent:
        Ground-truth latent taste/attribute vectors (float32). Not given to the
        model; used only so tests can check learned similarity correlates with it.
    val_user_pos:
        Mapping ``user_id -> set(item_id)`` of held-out positives per user.
    item_popularity:
        ``(num_items,)`` float array of train interaction counts (popularity prior).
    """

    num_users: int
    num_items: int
    train_pairs: torch.Tensor
    val_pairs: torch.Tensor
    user_feats: torch.Tensor
    item_feats: torch.Tensor
    user_latent: np.ndarray
    item_latent: np.ndarray
    val_user_pos: dict[int, set[int]]
    item_popularity: np.ndarray

    def affinity(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        """Ground-truth latent affinity (dot product) for aligned id arrays."""
        u = self.user_latent[user_ids]
        v = self.item_latent[item_ids]
        return np.sum(u * v, axis=-1)


def generate_dataset(
    num_users: int = 300,
    num_items: int = 400,
    latent_dim: int = 8,
    num_numeric_feats: int = 4,
    interactions_per_user: int = 20,
    val_fraction: float = 0.2,
    affinity_scale: float = 2.5,
    seed: int = 0,
) -> RecDataset:
    """Generate a synthetic dataset with recoverable latent structure.

    For each user we sample positive items with probability proportional to a
    softmax over the latent affinity ``affinity_scale * <u, v>``. Because the
    signal lives in the latent geometry, dot-product retrieval in a well-trained
    embedding space beats popularity/random baselines.
    """
    rng = np.random.default_rng(seed)

    # Latent taste/attribute vectors. Give items a mild popularity bias via norm.
    user_latent = rng.normal(size=(num_users, latent_dim)).astype(np.float32)
    item_latent = rng.normal(size=(num_items, latent_dim)).astype(np.float32)

    # Numeric side features: partly informative (correlated with a couple latent
    # dims) and partly noise, mirroring real feature tables.
    def make_feats(latent: np.ndarray, n: int) -> np.ndarray:
        k = min(num_numeric_feats, latent.shape[1])
        feats = np.zeros((latent.shape[0], num_numeric_feats), dtype=np.float32)
        feats[:, :k] = latent[:, :k] + rng.normal(scale=0.5, size=(latent.shape[0], k))
        if num_numeric_feats > k:
            feats[:, k:] = rng.normal(size=(latent.shape[0], num_numeric_feats - k))
        return feats.astype(np.float32)

    user_feats = make_feats(user_latent, num_users)
    item_feats = make_feats(item_latent, num_items)

    # Per-item global popularity prior (some items are broadly appealing).
    item_bias = rng.normal(scale=0.5, size=num_items).astype(np.float32)

    logits = affinity_scale * (user_latent @ item_latent.T) + item_bias[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    train_rows: list[tuple[int, int]] = []
    val_rows: list[tuple[int, int]] = []
    val_user_pos: dict[int, set[int]] = {}

    for u in range(num_users):
        n_pos = interactions_per_user
        chosen = rng.choice(num_items, size=n_pos, replace=False, p=probs[u])
        chosen = np.unique(chosen)
        rng.shuffle(chosen)
        n_val = max(1, int(round(len(chosen) * val_fraction)))
        val_items = chosen[:n_val]
        train_items = chosen[n_val:]
        for it in train_items:
            train_rows.append((u, int(it)))
        if len(val_items) > 0:
            val_user_pos[u] = set(int(x) for x in val_items)
            for it in val_items:
                val_rows.append((u, int(it)))

    train_pairs = torch.tensor(train_rows, dtype=torch.long)
    val_pairs = torch.tensor(val_rows, dtype=torch.long)

    item_popularity = np.zeros(num_items, dtype=np.float64)
    for _, it in train_rows:
        item_popularity[it] += 1.0

    return RecDataset(
        num_users=num_users,
        num_items=num_items,
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        user_feats=torch.tensor(user_feats),
        item_feats=torch.tensor(item_feats),
        user_latent=user_latent,
        item_latent=item_latent,
        val_user_pos=val_user_pos,
        item_popularity=item_popularity,
    )
