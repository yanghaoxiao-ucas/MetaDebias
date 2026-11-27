"""More robust doubly robust estimation (Guo et al., 2021)."""
from utils.baseline_training import fit_weighted
from .dr import risk


SETTINGS = {"coat": ((.001, 1e-6), (.001, 1e-3)), "yahoo": ((.001, 1e-5), (.005, 1e-5))}


def imputation_weights(observed, propensity):
    return (observed / propensity) * ((1 - propensity) / propensity)


def train(args, data, features):
    return fit_weighted(args, data, features, *SETTINGS[data.name], risk,
                        imputation_weights=imputation_weights)
