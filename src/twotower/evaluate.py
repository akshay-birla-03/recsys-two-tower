"""Evaluation: retrieval metrics vs baselines + affinity correlation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import RecDataset
from .metrics import ndcg_at_k, precision_at_k, recall_at_k
from .model import TwoTower
from .retrieval import ItemIndex


@dataclass
class EvalResult:
    recall_at_k: float
    precision_at_k: float
    ndcg_at_k: float
    popularity_recall_at_k: float
    random_recall_at_k: float
    affinity_correlation: float
    k: int

    def as_dict(self) -> dict[str, float]:
        return {
            "recall_at_k": self.recall_at_k,
            "precision_at_k": self.precision_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "popularity_recall_at_k": self.popularity_recall_at_k,
            "random_recall_at_k": self.random_recall_at_k,
            "affinity_correlation": self.affinity_correlation,
            "k": self.k,
        }


def _train_positives(dataset: RecDataset) -> dict[int, set[int]]:
    seen: dict[int, set[int]] = {}
    for u, i in dataset.train_pairs.tolist():
        seen.setdefault(u, set()).add(i)
    return seen


def evaluate_model(
    model: TwoTower,
    dataset: RecDataset,
    k: int = 10,
    seed: int = 0,
) -> EvalResult:
    """Compute mean Recall@K / Precision@K / NDCG@K for val users, plus baselines.

    Retrieval excludes items the user already interacted with in train. Also
    reports Pearson correlation between learned scores and ground-truth affinity.
    """
    model.eval()
    all_item_ids = torch.arange(dataset.num_items)
    index = ItemIndex.build(model, all_item_ids, dataset.item_feats)

    train_seen = _train_positives(dataset)
    val_users = sorted(dataset.val_user_pos.keys())

    # Popularity baseline: same ranking for everyone (by train popularity).
    pop_order = np.argsort(-dataset.item_popularity).tolist()

    rng = np.random.default_rng(seed)

    recalls, precisions, ndcgs = [], [], []
    pop_recalls, rand_recalls = [], []

    # Retrieve extra to allow filtering already-seen train items.
    retrieve_k = min(dataset.num_items, k + max(len(s) for s in train_seen.values()) + k)

    with torch.no_grad():
        u_ids_t = torch.tensor(val_users, dtype=torch.long)
        u_emb = model.embed_users(u_ids_t, dataset.user_feats[u_ids_t])
        _, top_ids = index.retrieve(u_emb, retrieve_k)
    top_ids = top_ids.tolist()

    for row, u in enumerate(val_users):
        relevant = dataset.val_user_pos[u]
        seen = train_seen.get(u, set())

        ranked = [i for i in top_ids[row] if i not in seen][:k]
        recalls.append(recall_at_k(ranked, relevant, k))
        precisions.append(precision_at_k(ranked, relevant, k))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))

        pop_ranked = [i for i in pop_order if i not in seen][:k]
        pop_recalls.append(recall_at_k(pop_ranked, relevant, k))

        candidates = [i for i in range(dataset.num_items) if i not in seen]
        rand_ranked = rng.choice(candidates, size=min(k, len(candidates)),
                                 replace=False).tolist()
        rand_recalls.append(recall_at_k(rand_ranked, relevant, k))

    affinity_corr = _affinity_correlation(model, dataset, seed=seed)

    return EvalResult(
        recall_at_k=float(np.mean(recalls)),
        precision_at_k=float(np.mean(precisions)),
        ndcg_at_k=float(np.mean(ndcgs)),
        popularity_recall_at_k=float(np.mean(pop_recalls)),
        random_recall_at_k=float(np.mean(rand_recalls)),
        affinity_correlation=affinity_corr,
        k=k,
    )


def _affinity_correlation(
    model: TwoTower,
    dataset: RecDataset,
    num_samples: int = 4000,
    seed: int = 0,
) -> float:
    """Pearson r between learned user-item scores and ground-truth latent affinity."""
    rng = np.random.default_rng(seed + 1)
    u_ids = rng.integers(0, dataset.num_users, size=num_samples)
    i_ids = rng.integers(0, dataset.num_items, size=num_samples)

    with torch.no_grad():
        scores = model.score(
            torch.tensor(u_ids, dtype=torch.long),
            dataset.user_feats[torch.tensor(u_ids, dtype=torch.long)],
            torch.tensor(i_ids, dtype=torch.long),
            dataset.item_feats[torch.tensor(i_ids, dtype=torch.long)],
        ).numpy()

    affinity = dataset.affinity(u_ids, i_ids)
    if np.std(scores) == 0 or np.std(affinity) == 0:
        return 0.0
    return float(np.corrcoef(scores, affinity)[0, 1])
