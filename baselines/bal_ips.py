"""Balanced IPS (Li et al., WWW 2023) with the complete observational source as auxiliary data."""
from utils.balancing import balancing_weights, calibrate, inverse_class_propensities, values
from utils.baseline_training import make_head
from utils.data_loader import chunks
from utils.training import fit


# Predictor and balancing head (learning rate, weight decay). The balancing coefficient is one.
SETTINGS = {"coat": ((.005, 1.), (.005, 1.)), "yahoo": ((.001, 10.), (.05, 1.))}


def train(args, data, features):
    pred_settings, weight_settings = SETTINGS[data.name]
    predictor, pred_opt = make_head(data.device, pred_settings)
    weight, weight_opt = make_head(data.device, weight_settings)
    inverse_p = inverse_class_propensities(data, features)

    def step(users, items, rating, observed):
        take = observed.bool()
        if not take.any():
            return False
        u, i, y = users[take], items[take], rating[take]
        inv = inverse_p[y.long()]
        complete = features.complete(u, i)
        if complete.any():
            error = (values(predictor, features, u, i, args.chunk_size) - y).square()
            target = error[complete].mean()
            calibrate(weight, weight_opt, features, u, i, inv * error, len(users),
                      target, 0., 1., args.chunk_size)

        weights = balancing_weights(weight, features, u, i, args.chunk_size) * inv
        pred_opt.zero_grad(set_to_none=True)
        for u, i, y, w in chunks((u, i, y, weights), args.chunk_size):
            error = (predictor(features.pairs(u, i)) - y).square()
            (w * error).sum().backward()
        pred_opt.step()

    return fit(args, data, features, predictor, step)
