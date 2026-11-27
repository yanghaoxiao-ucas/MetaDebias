"""ESCM² with doubly robust correction (Wang et al., 2022)."""
from utils.baseline_training import JointSettings, fit_joint
from .esmm import objective as esmm_loss


SETTINGS = {
    "coat": JointSettings((.001, .1), (.001, .1), joint_weight=1, correction_weight=10,
                         imputation=(.001, .1), imputation_weight=1),
    "yahoo": JointSettings((.001, .1), (.001, .1), joint_weight=1, correction_weight=1,
                         imputation=(.001, .1), imputation_weight=.1),
}


def objective(prediction, exposure, rating, observed, settings, imputed):
    base = esmm_loss(prediction, exposure, rating, observed, settings)
    weight = observed / exposure.detach().clamp_min(.05)
    error = (prediction - rating).square()
    proxy = (prediction - imputed.detach()).square()
    dr_risk = proxy + weight * (error - proxy)
    fitted_error = (prediction.detach() - imputed).square()
    imputation_loss = weight * (fitted_error - error.detach()).square()
    return base + settings.correction_weight * dr_risk + settings.imputation_weight * imputation_loss


def train(args, data, features):
    return fit_joint(args, data, features, SETTINGS[data.name], objective)
