"""In-batch sampled-softmax / InfoNCE contrastive loss.

Given a batch of ``B`` aligned (user, positive-item) embeddings, we treat the
other ``B - 1`` items in the batch as negatives for each user. The loss is the
cross-entropy of a softmax over the ``B x B`` similarity matrix with the diagonal
(the true positives) as targets.
"""

from __future__ import annotations

import torch
from torch import nn


def in_batch_softmax_loss(
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """InfoNCE loss with in-batch negatives.

    Parameters
    ----------
    user_emb, item_emb:
        ``(B, D)`` aligned embeddings; row ``i`` of ``item_emb`` is the positive
        for row ``i`` of ``user_emb``.
    temperature:
        Softmax temperature; lower sharpens the distribution.
    """
    if user_emb.shape != item_emb.shape:
        raise ValueError("user_emb and item_emb must have the same shape")
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    logits = (user_emb @ item_emb.t()) / temperature  # (B, B)
    targets = torch.arange(user_emb.shape[0], device=user_emb.device)
    return nn.functional.cross_entropy(logits, targets)
