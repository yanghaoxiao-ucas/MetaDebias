"""Inverse propensity scoring (IPS)."""
from utils.baseline_training import fit_weighted


# Predictor and exposure Adam settings (learning rate, weight decay).
SETTINGS = {"coat": ((.001, 1e-3), (.001, 1e-4)), "yahoo": ((.005, 1e-3), (.001, 1e-3))}


def risk(error, proxy, observed, propensity):
    return (observed / propensity) * error


def train(args, data, features):
    return fit_weighted(args, data, features, *SETTINGS[data.name], risk)
