"""ESCM² with IPS correction (Wang et al., 2022)."""
from utils.baseline_training import JointSettings, fit_joint
from .esmm import objective as esmm_loss


SETTINGS = {
    "coat": JointSettings((.005, .1), (.001, .1), joint_weight=5, correction_weight=1),
    "yahoo": JointSettings((.005, .1), (.001, .1), joint_weight=1, correction_weight=1),
}


def objective(prediction, exposure, rating, observed, settings, imputed=None):
    base = esmm_loss(prediction, exposure, rating, observed, settings)
    weight = observed / exposure.detach().clamp_min(.05)
    error = (prediction - rating).square()
    return base + settings.correction_weight * weight * error


def train(args, data, features):
    return fit_joint(args, data, features, SETTINGS[data.name], objective)
