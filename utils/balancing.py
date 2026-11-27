"""Class propensities and blockwise balancing against the complete observational source."""
import torch

from .data_loader import chunks


def inverse_class_propensities(data, features):
    users = torch.as_tensor(data.rows, dtype=torch.long, device=data.device)
    items = torch.as_tensor(data.cols, dtype=torch.long, device=data.device)
    labels = (data.matrix[users, items] == 2).long()
    complete = features.complete(users, items)
    if not complete.any():
        raise ValueError("Balancing requires observed ratings in the complete source.")
    observed_counts = torch.bincount(labels, minlength=2).float()
    complete_counts = torch.bincount(labels[complete], minlength=2).float()
    # Fall back to Laplace smoothing when a binary class is absent.
    if (complete_counts == 0).any() or (observed_counts == 0).any():
        observed_counts += 1
        complete_counts += 1
    exposure_rate = len(users) / (data.shape[0] * data.shape[1])
    p = exposure_rate * (observed_counts / observed_counts.sum()) / (complete_counts / complete_counts.sum())
    return p.clamp_max(1).reciprocal()


@torch.no_grad()
def values(head, features, users, items, chunk_size):
    return torch.cat([head(features.pairs(u, i)) for u, i in chunks((users, items), chunk_size)])


def balancing_weights(head, features, users, items, chunk_size):
    scores = values(head, features, users, items, chunk_size).clamp_min(.05)
    return scores / scores.mean()


def calibrate(head, optimizer, features, users, items, signal, size, target, fixed, penalty, chunk_size):
    """Fit positive weights of mean 1/size on this head's support (Li et al., Eqs. 7–12)."""
    scores = values(head, features, users, items, chunk_size).clamp_min(.05).requires_grad_()
    weights = scores / scores.mean() / size
    discrepancy = (weights * signal).sum() + fixed - target
    loss = penalty * discrepancy.square() - (weights * weights.log()).sum()
    # Normalization and the discrepancy both couple all scores. Differentiate the
    # small vector objective first, then backpropagate through the feature chunks.
    gradient, = torch.autograd.grad(loss, scores)
    optimizer.zero_grad(set_to_none=True)
    for u, i, g in chunks((users, items, gradient), chunk_size):
        head(features.pairs(u, i)).clamp_min(.05).backward(g)
    optimizer.step()
