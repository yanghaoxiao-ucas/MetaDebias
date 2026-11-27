"""Self-normalized inverse propensity scoring (Swaminathan & Joachims, 2015)."""
from utils.baseline_training import fit_weighted
from .ips import SETTINGS, risk


def normalizer(observed, propensity):
    """Sum of the inverse propensity weights over the whole optimizer block."""
    return (observed / propensity).sum()


def train(args, data, features):
    return fit_weighted(args, data, features, *SETTINGS[data.name], risk, normalizer=normalizer)
