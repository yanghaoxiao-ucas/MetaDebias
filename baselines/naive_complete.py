"""Naive† in the journal extension: fit Naive using only observed D1 ratings."""
from . import naive


def train(args, data, features):
    return naive.train(args, data, features, include=features.complete)
