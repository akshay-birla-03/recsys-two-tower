"""Command-line interface: generate -> train -> evaluate."""

from __future__ import annotations

import argparse

from .data import generate_dataset
from .evaluate import evaluate_model
from .train import TrainConfig, train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="twotower",
        description="Two-tower retrieval recommender: generate, train, evaluate.",
    )
    p.add_argument("--users", type=int, default=300)
    p.add_argument("--items", type=int, default=400)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print(f"Generating dataset: {args.users} users x {args.items} items ...")
    ds = generate_dataset(num_users=args.users, num_items=args.items, seed=args.seed)
    print(
        f"  train pairs={ds.train_pairs.shape[0]} "
        f"val pairs={ds.val_pairs.shape[0]} val users={len(ds.val_user_pos)}"
    )

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        temperature=args.temperature,
        seed=args.seed,
    )
    print(f"Training two-tower ({cfg.epochs} epochs) ...")
    result = train(ds, cfg)
    print(f"  loss: {result.history[0]:.4f} -> {result.history[-1]:.4f}")

    res = evaluate_model(result.model, ds, k=args.k, seed=args.seed)
    print(f"\nHeld-out metrics @ K={args.k}:")
    print(f"  Recall@{args.k}     model={res.recall_at_k:.4f}  "
          f"popularity={res.popularity_recall_at_k:.4f}  random={res.random_recall_at_k:.4f}")
    print(f"  Precision@{args.k}  model={res.precision_at_k:.4f}")
    print(f"  NDCG@{args.k}       model={res.ndcg_at_k:.4f}")
    print(f"  Affinity correlation (learned vs latent): r={res.affinity_correlation:.4f}")

    lift = (res.recall_at_k / res.popularity_recall_at_k) if res.popularity_recall_at_k else float("inf")
    print(f"\n  Recall lift over popularity: {lift:.2f}x")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
