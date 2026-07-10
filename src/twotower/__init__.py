"""recsys-two-tower: a PyTorch two-tower (dual-encoder) retrieval recommender."""

from __future__ import annotations

from .data import RecDataset, generate_dataset
from .evaluate import EvalResult, evaluate_model
from .losses import in_batch_softmax_loss
from .metrics import (
    average_precision_at_k,
    dcg_at_k,
    map_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
from .model import ItemTower, TwoTower, UserTower
from .retrieval import ItemIndex, retrieve_for_users
from .train import TrainConfig, TrainResult, seed_everything, train

__version__ = "0.1.0"

__all__ = [
    "RecDataset",
    "generate_dataset",
    "TwoTower",
    "UserTower",
    "ItemTower",
    "in_batch_softmax_loss",
    "recall_at_k",
    "precision_at_k",
    "ndcg_at_k",
    "dcg_at_k",
    "average_precision_at_k",
    "map_at_k",
    "ItemIndex",
    "retrieve_for_users",
    "TrainConfig",
    "TrainResult",
    "train",
    "seed_everything",
    "evaluate_model",
    "EvalResult",
    "__version__",
]
