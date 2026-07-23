# recsys-two-tower

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay-birla-03/recsys-two-tower/blob/main/notebooks/Run_in_Colab.ipynb)

![Recall@K: two-tower model vs popularity and random baselines](docs/images/hero.png)

A compact, **tested** PyTorch **two-tower (dual-encoder) retrieval recommender** for
e-commerce / streaming personalization. A **user tower** and an **item tower** each
encode into a shared embedding space; training uses **in-batch negative sampling** with
a **sampled-softmax / InfoNCE** contrastive loss; retrieval ranks items by **dot-product
similarity**. Everything runs **offline, CPU-only, in well under a minute**.

The synthetic data has genuine **latent structure** (hidden per-user taste and per-item
attribute vectors), so a model that recovers that geometry measurably beats popularity
and random baselines — and the tests assert it.

## Architecture

```
        user id + numeric feats            item id + numeric feats
                 |                                   |
          [ Embedding ]                       [ Embedding ]
                 |                                   |
        concat + MLP (ReLU)                 concat + MLP (ReLU)
                 |                                   |
           L2-normalize                       L2-normalize
                 |                                   |
            u  (D-dim)  ------ dot product ------  v  (D-dim)
                                  |
                          similarity  s = <u, v>   (cosine)

Training:  in-batch negatives                Serving:
  B pairs -> B x B sim matrix                  1. precompute all item vectors once
  diagonal = positives                         2. ANN / dot-product top-K per user
  softmax cross-entropy (InfoNCE)              3. cheap: user tower runs at request time
```

### Why two towers?

The user and item encoders are **independent** — they never see each other until the
final dot product. That decoupling is what makes dual encoders scale to catalogs with
millions of items:

- **Item embeddings are precomputed once** and stored in an ANN index (FAISS, ScaNN, HNSW).
- At request time you run **only the small user tower**, then do an approximate
  nearest-neighbor lookup — sublinear in catalog size.
- Retrieval is a first-stage *candidate generator*; a heavier cross-attention ranker can
  re-score the top few hundred candidates downstream.

### In-batch negatives / InfoNCE

For a batch of `B` aligned `(user, positive_item)` pairs we compute the `B x B` matrix of
user-item similarities. For each user, the matching item on the diagonal is the positive
and the **other `B-1` items in the batch are treated as negatives**. The loss is softmax
cross-entropy over each row with the diagonal as the target (temperature-scaled):

```
L = mean_i  -log  exp(<u_i, v_i> / T) / sum_j exp(<u_i, v_j> / T)
```

This is cheap (negatives come for free from the batch) and is the standard workhorse loss
for retrieval two-tower models.

## Measured results

Real numbers from `twotower --epochs 10` (300 users, 400 items, seed 0, CPU):

| Metric              | Model  | Popularity | Random |
|---------------------|--------|-----------|--------|
| **Recall@10**       | 0.1950 | 0.0833    | 0.0267 |
| Precision@10        | 0.0780 | –         | –      |
| NDCG@10             | 0.1401 | –         | –      |

- **2.34x** the popularity baseline's Recall@10, and **~7.3x** the random rate.
- **Affinity correlation** (learned user-item score vs. ground-truth latent affinity):
  **r = 0.57** — the model genuinely recovers the hidden taste geometry.

Training loss over 10 epochs: `5.53 -> 4.15`. Full run finishes in a couple of seconds.
(Numbers are reproducible with the fixed seed; exact values may shift slightly across
PyTorch/BLAS builds.)

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Usage

CLI (generate -> train -> evaluate vs. baselines):

```bash
twotower --users 300 --items 400 --epochs 10 --k 10
```

Library:

```python
from twotower import generate_dataset, train, TrainConfig, evaluate_model
from twotower import ItemIndex, retrieve_for_users
import torch

ds = generate_dataset(num_users=300, num_items=400, seed=0)
result = train(ds, TrainConfig(epochs=10, seed=0))

# Evaluate held-out Recall@K / NDCG@K vs popularity & random baselines
res = evaluate_model(result.model, ds, k=10)
print(res.as_dict())

# Precompute the item index once, then retrieve top-K for any users
index = ItemIndex.build(result.model, torch.arange(ds.num_items), ds.item_feats)
users = torch.arange(5)
top_items = retrieve_for_users(result.model, index, users, ds.user_feats[users], k=10)
```

## Package layout

| Module                  | Responsibility                                                        |
|-------------------------|-----------------------------------------------------------------------|
| `twotower.data`         | Synthetic interactions with latent factors + side features           |
| `twotower.model`        | `UserTower`, `ItemTower`, `TwoTower` (L2-normalized, `score`)         |
| `twotower.losses`       | In-batch sampled-softmax / InfoNCE contrastive loss                  |
| `twotower.train`        | Deterministic training loop with in-batch negatives                  |
| `twotower.retrieval`    | `ItemIndex` (precompute) + top-K dot-product retrieval               |
| `twotower.metrics`      | `recall_at_k`, `precision_at_k`, `ndcg_at_k`, `map_at_k`             |
| `twotower.evaluate`     | Mean Recall@K/NDCG@K vs baselines + affinity correlation             |
| `twotower.cli`          | `twotower` command                                                    |

## Testing

```bash
python -m pytest -q
```

26 tests covering: hand-computed metric values (recall/precision/NDCG/MAP), data-generator
determinism and that positives correlate with latent affinity, model output shapes and
L2-normalization, that the loss decreases, that retrieval returns K distinct valid items,
and an **end-to-end quality bar** — after a short training run the held-out **Recall@10
beats the popularity baseline, is at least 2x the random rate, and the learned scores
correlate with ground-truth affinity (r >= 0.3)**.

## Honest limitations

- The dataset is **synthetic**; it validates the learning machinery and evaluation, not
  real-world catalog behavior.
- Retrieval here is **exact** brute-force dot product. The API mirrors an ANN index but
  does not ship one — swap in FAISS/ScaNN for production scale.
- No cold-start / streaming updates, no multi-task heads, no negative-sampling corrections
  (e.g. logQ correction for popularity bias) — deliberately kept minimal and readable.

## License

MIT — see [LICENSE](LICENSE).
