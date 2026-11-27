"""AUC, mean squared error and per-user ranking on held-out ratings."""
import numpy as np
import torch


def ranking_at_five(rows, scores):
    # Candidate items are the user's held-out rated items. Break score ties by item ID.
    order = np.lexsort((rows[:, 1], -scores, rows[:, 0]))
    users = rows[order, 0]
    labels = rows[order, 2] >= 4
    groups = np.split(labels, np.flatnonzero(np.diff(users)) + 1)
    discount = 1 / np.log2(np.arange(2, 7))
    recalls, ndcgs = [], []
    for group in groups:
        positives = group.sum()
        if positives:
            top = group[:5]
            recalls.append(top.sum() / positives)
            ndcgs.append((top @ discount[:len(top)]) / discount[:min(5, positives)].sum())
    return {"Recall@5": float(np.mean(recalls)), "NDCG@5": float(np.mean(ndcgs))}


@torch.no_grad()
def evaluate(model, features, rows, ranking=False):
    device = features.users.device
    scores = []
    for start in range(0, len(rows), 4096):
        batch = torch.as_tensor(rows[start:start + 4096, :2], device=device, dtype=torch.long)
        scores.append(model(features.pairs(batch[:, 0], batch[:, 1], evaluation=True)).cpu().numpy())
    scores = np.concatenate(scores).astype(np.float64)
    if not np.isfinite(scores).all():
        raise FloatingPointError("The predictor produced a non-finite score")
    labels = rows[:, 2] >= 4
    positives = labels.sum()
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("AUC requires both positive and negative held-out ratings")
    # One-based midranks give half credit to positive/negative score ties.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - (counts - 1) / 2)[inverse]
    auc = (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    result = {"AUC": float(auc), "MSE": float(np.mean((scores - labels) ** 2))}
    if ranking:
        result.update(ranking_at_five(rows, scores))
    return result


def metrics_text(metrics):
    return " ".join(f"{key}={value:.6f}" for key, value in metrics.items())
