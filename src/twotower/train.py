"""Deterministic training loop with in-batch negatives."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .data import RecDataset
from .losses import in_batch_softmax_loss
from .model import TwoTower


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 5e-3
    weight_decay: float = 1e-6
    temperature: float = 0.1
    embed_dim: int = 32
    id_embed_dim: int = 32
    hidden_dim: int = 64
    seed: int = 0


@dataclass
class TrainResult:
    model: TwoTower
    history: list[float] = field(default_factory=list)


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train(dataset: RecDataset, config: TrainConfig | None = None) -> TrainResult:
    """Train a two-tower model on positive pairs with in-batch negatives.

    Deterministic given ``config.seed``.
    """
    cfg = config or TrainConfig()
    seed_everything(cfg.seed)

    model = TwoTower(
        num_users=dataset.num_users,
        num_items=dataset.num_items,
        num_user_numeric=dataset.user_feats.shape[1],
        num_item_numeric=dataset.item_feats.shape[1],
        id_embed_dim=cfg.id_embed_dim,
        hidden_dim=cfg.hidden_dim,
        embed_dim=cfg.embed_dim,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    ds = TensorDataset(dataset.train_pairs[:, 0], dataset.train_pairs[:, 1])
    generator = torch.Generator()
    generator.manual_seed(cfg.seed)
    loader = DataLoader(
        ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0, generator=generator
    )

    user_feats = dataset.user_feats
    item_feats = dataset.item_feats

    history: list[float] = []
    model.train()
    for _epoch in range(cfg.epochs):
        epoch_loss = 0.0
        n_batches = 0
        for u_ids, i_ids in loader:
            if u_ids.shape[0] < 2:
                continue  # in-batch negatives need >= 2 samples
            u_emb = model.embed_users(u_ids, user_feats[u_ids])
            i_emb = model.embed_items(i_ids, item_feats[i_ids])
            loss = in_batch_softmax_loss(u_emb, i_emb, temperature=cfg.temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        history.append(epoch_loss / max(n_batches, 1))

    return TrainResult(model=model, history=history)
