"""Entire-space multi-task model (Ma et al., 2018), adapted to explicit ratings."""
from utils.baseline_training import JointSettings, fit_joint


SETTINGS = {
    "coat": JointSettings((.01, 1e-4), (.005, .1), joint_weight=10),
    "yahoo": JointSettings((.001, 1e-5), (.001, .05), joint_weight=1),
}


def objective(prediction, exposure, rating, observed, settings, imputed=None):
    joint_error = (exposure * prediction - observed * rating).square()
    return (exposure - observed).square() + settings.joint_weight * joint_error


def train(args, data, features):
    return fit_joint(args, data, features, SETTINGS[data.name], objective)
