"""Naive regression on observed ratings."""
from torch.nn import functional as F

from utils.baseline_training import make_head
from utils.data_loader import chunks
from utils.training import fit


SETTINGS = {"coat": (.001, .1), "yahoo": (.001, 1e-3)}


def train(args, data, features, *, include=None):
    predictor, optimizer = make_head(data.device, SETTINGS[data.name])

    def step(users, items, rating, observed):
        take = observed.bool()
        if include is not None:
            take &= include(users, items)
        if not take.any():
            return False
        optimizer.zero_grad(set_to_none=True)
        for u, i, y, eligible in chunks((users, items, rating, take), args.chunk_size):
            if eligible.any():
                prediction = predictor(features.pairs(u[eligible], i[eligible]))
                F.mse_loss(prediction, y[eligible], reduction="sum").backward()
        optimizer.step()

    return fit(args, data, features, predictor, step)
