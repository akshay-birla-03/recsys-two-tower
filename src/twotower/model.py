"""Two-tower (dual-encoder) model.

Each tower embeds an id (learned embedding) concatenated with numeric side
features through an MLP into a shared ``embed_dim`` space, then L2-normalizes.
Similarity between a user and item is the dot product of the two normalized
embeddings (equivalently cosine similarity).
"""

from __future__ import annotations

import torch
from torch import nn


class _Tower(nn.Module):
    """Embedding + MLP tower producing L2-normalized vectors."""

    def __init__(
        self,
        num_ids: int,
        num_numeric: int,
        id_embed_dim: int = 32,
        hidden_dim: int = 64,
        embed_dim: int = 32,
    ) -> None:
        super().__init__()
        self.id_embedding = nn.Embedding(num_ids, id_embed_dim)
        in_dim = id_embed_dim + num_numeric
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, ids: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        emb = self.id_embedding(ids)
        x = torch.cat([emb, feats], dim=-1)
        z = self.mlp(x)
        return nn.functional.normalize(z, p=2, dim=-1)


class UserTower(_Tower):
    """Encodes users into the shared embedding space."""


class ItemTower(_Tower):
    """Encodes items into the shared embedding space."""


class TwoTower(nn.Module):
    """User + item towers producing L2-normalized embeddings in a shared space."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        num_user_numeric: int,
        num_item_numeric: int,
        id_embed_dim: int = 32,
        hidden_dim: int = 64,
        embed_dim: int = 32,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.user_tower = UserTower(
            num_users, num_user_numeric, id_embed_dim, hidden_dim, embed_dim
        )
        self.item_tower = ItemTower(
            num_items, num_item_numeric, id_embed_dim, hidden_dim, embed_dim
        )

    def embed_users(self, user_ids: torch.Tensor, user_feats: torch.Tensor) -> torch.Tensor:
        return self.user_tower(user_ids, user_feats)

    def embed_items(self, item_ids: torch.Tensor, item_feats: torch.Tensor) -> torch.Tensor:
        return self.item_tower(item_ids, item_feats)

    def score(
        self,
        user_ids: torch.Tensor,
        user_feats: torch.Tensor,
        item_ids: torch.Tensor,
        item_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Elementwise dot-product score for aligned user/item batches."""
        u = self.embed_users(user_ids, user_feats)
        v = self.embed_items(item_ids, item_feats)
        return (u * v).sum(dim=-1)
