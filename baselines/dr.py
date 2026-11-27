"""Doubly robust risk with an inverse-propensity-weighted error imputer."""
from utils.baseline_training import fit_weighted


SETTINGS = {"coat": ((.001, 1e-6), (.001, 1e-6)), "yahoo": ((.001, 1e-5), (.005, 1e-5))}


def risk(error, proxy, observed, propensity):
    return proxy + (observed / propensity) * (error - proxy)


def imputation_weights(observed, propensity):
    return observed / propensity


def train(args, data, features):
    return fit_weighted(args, data, features, *SETTINGS[data.name], risk,
                        imputation_weights=imputation_weights)
