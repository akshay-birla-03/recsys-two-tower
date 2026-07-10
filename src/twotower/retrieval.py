"""Item embedding index + top-K dot-product retrieval.

In production the item embeddings are precomputed once and served from an ANN
index; here we keep it exact (brute-force dot product) but with the same API:
build an index, then retrieve top-K per user embedding.
"""

from __future__ import annotations

import torch

from .model import TwoTower


class ItemIndex:
    """Holds precomputed item embeddings for dot-product retrieval."""

    def __init__(self, item_embeddings: torch.Tensor, item_ids: torch.Tensor) -> None:
        if item_embeddings.shape[0] != item_ids.shape[0]:
            raise ValueError("item_embeddings and item_ids must align")
        self.item_embeddings = item_embeddings
        self.item_ids = item_ids

    @classmethod
    def build(cls, model: TwoTower, item_ids: torch.Tensor,
              item_feats: torch.Tensor) -> "ItemIndex":
        """Precompute normalized item embeddings for all items."""
        model.eval()
        with torch.no_grad():
            emb = model.embed_items(item_ids, item_feats)
        return cls(emb, item_ids)

    def retrieve(self, user_embeddings: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(scores, item_ids)`` of the top-k items per user embedding.

        ``user_embeddings`` is ``(B, D)``; outputs are ``(B, k)``.
        """
        if k <= 0:
            raise ValueError("k must be positive")
        k = min(k, self.item_embeddings.shape[0])
        scores = user_embeddings @ self.item_embeddings.t()  # (B, num_items)
        top_scores, top_idx = torch.topk(scores, k, dim=-1)
        top_ids = self.item_ids[top_idx]
        return top_scores, top_ids


def retrieve_for_users(
    model: TwoTower,
    index: ItemIndex,
    user_ids: torch.Tensor,
    user_feats: torch.Tensor,
    k: int,
) -> torch.Tensor:
    """Convenience: embed users then retrieve top-k item ids as a ``(B, k)`` tensor."""
    model.eval()
    with torch.no_grad():
        u = model.embed_users(user_ids, user_feats)
    _, ids = index.retrieve(u, k)
    return ids
