"""DR-MSE with equal variance and squared-bias coefficients (Dai et al., 2022)."""
from utils.baseline_training import fit_weighted
from .dr import risk


SETTINGS = {"coat": ((.001, 1e-5), (.001, 1e-3)), "yahoo": ((.001, 1e-5), (.005, 1e-5))}


def imputation_weights(observed, propensity):
    ips = observed / propensity
    odds = (1 - propensity) / propensity
    return ips * odds + ips * odds.square()


def train(args, data, features):
    return fit_weighted(args, data, features, *SETTINGS[data.name], risk,
                        imputation_weights=imputation_weights)
