"""Shared optimizer steps for the rating baselines. Objectives live in baselines/."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .data_loader import chunks
from .training import fit, network


def make_head(device, settings, *, logits=False):
    lr, decay = settings
    model = network(32, device)
    if logits:
        model[-2] = torch.nn.Identity()
    return model, torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)


def fit_weighted(args, data, features, prediction, exposure, risk, *,
                 normalizer=None, imputation_weights=None, imputation=None):
    predictor, pred_opt = make_head(data.device, prediction)
    propensity, prop_opt = make_head(data.device, exposure)
    imputer = None
    if imputation_weights is not None:
        imputer, imp_opt = make_head(data.device, imputation or exposure)

    def step(*batch):
        n = len(batch[0])
        prop_opt.zero_grad(set_to_none=True)
        for u, i, _, o in chunks(batch, args.chunk_size):
            p = propensity(features.pairs(u, i))
            (F.binary_cross_entropy(p, o, reduction="sum") / n).backward()
        prop_opt.step()

        with torch.no_grad():
            p = torch.cat([propensity(features.pairs(u, i)).clamp_min(.05)
                           for u, i, _, _ in chunks(batch, args.chunk_size)])
        denominator = n if normalizer is None else normalizer(batch[3], p)
        if normalizer is not None and denominator == 0:
            return False
        weighted = (*batch, p)

        if imputer is not None:
            imp_opt.zero_grad(set_to_none=True)
            for u, i, y, o, p in chunks(weighted, args.chunk_size):
                x = features.pairs(u, i)
                pred = predictor(x).detach()
                error = (pred - y).square()
                proxy = (pred - imputer(x)).square()
                weights = imputation_weights(o, p)
                (weights * (proxy - error).square()).sum().backward()
            imp_opt.step()

        pred_opt.zero_grad(set_to_none=True)
        for u, i, y, o, p in chunks(weighted, args.chunk_size):
            x = features.pairs(u, i)
            pred = predictor(x)
            error = (pred - y).square()
            proxy = (pred - imputer(x).detach()).square() if imputer is not None else 0
            (risk(error, proxy, o, p).sum() / denominator).backward()
        pred_opt.step()

    return fit(args, data, features, predictor, step)


@dataclass(frozen=True)
class JointSettings:
    prediction: tuple[float, float]
    exposure: tuple[float, float]
    joint_weight: float
    correction_weight: float = 0.
    imputation: tuple[float, float] | None = None
    imputation_weight: float = 0.


def fit_joint(args, data, features, settings, objective):
    predictor, pred_opt = make_head(data.device, settings.prediction)
    exposure, exp_opt = make_head(data.device, settings.exposure)
    optimizers = [pred_opt, exp_opt]
    imputer = None
    if settings.imputation is not None:
        imputer, imp_opt = make_head(data.device, settings.imputation)
        optimizers.append(imp_opt)

    def step(*batch):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        count = len(batch[0])
        for u, i, y, o in chunks(batch, args.chunk_size):
            x = features.pairs(u, i)
            imputed = imputer(x) if imputer is not None else None
            loss = objective(predictor(x), exposure(x), y, o, settings, imputed)
            (loss.sum() / count).backward()
        for optimizer in optimizers:
            optimizer.step()

    return fit(args, data, features, predictor, step)
