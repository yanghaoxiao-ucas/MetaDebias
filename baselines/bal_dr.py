"""Balanced DR (Li et al., WWW 2023), with separate weights for imputation and correction."""
from utils.balancing import balancing_weights, calibrate, inverse_class_propensities, values
from utils.baseline_training import make_head
from utils.data_loader import chunks
from utils.training import fit


# Predictor, auxiliary heads, and coefficient of the balancing constraint.
SETTINGS = {"coat": ((.001, 10.), (.001, 1e-3), 1.), "yahoo": ((.005, 10.), (.05, 1e-3), 10.)}


def balanced_risk(prediction, rating, residual, population_weight, correction_weight):
    # The imputer models a signed rating residual. Fix its pseudo-rating when fitting the predictor.
    proxy = (prediction - (prediction.detach() + residual)).square()
    return population_weight * proxy + correction_weight * ((prediction - rating).square() - proxy)


def train(args, data, features):
    pred_settings, auxiliary_settings, penalty = SETTINGS[data.name]
    predictor, pred_opt = make_head(data.device, pred_settings)
    population, pop_opt = make_head(data.device, auxiliary_settings)
    correction, corr_opt = make_head(data.device, auxiliary_settings)
    imputer, imp_opt = make_head(data.device, auxiliary_settings, logits=True)
    inverse_p = inverse_class_propensities(data, features)

    def step(users, items, rating, observed):
        take = observed.bool()
        if not take.any():
            return False
        u, i, y = users[take], items[take], rating[take]
        inv = inverse_p[y.long()]
        prediction = values(predictor, features, u, i, args.chunk_size)
        residual_target = y - prediction
        imp_opt.zero_grad(set_to_none=True)
        for ou, oi, target, w in chunks((u, i, residual_target, inv), args.chunk_size):
            error = (imputer(features.pairs(ou, oi)) - target).square()
            ((w * error).sum() / len(u)).backward()
        imp_opt.step()

        residual = values(imputer, features, users, items, args.chunk_size)
        proxy = residual.square()
        error = residual_target.square()
        signal = inv * (error - proxy[take])
        size = len(users)
        corr_weights = balancing_weights(correction, features, u, i, args.chunk_size)
        complete = features.complete(u, i)
        if complete.any():
            target = error[complete].mean()
            fixed = (corr_weights * signal).sum() / size
            calibrate(population, pop_opt, features, users, items, proxy, size, target,
                      fixed, penalty, args.chunk_size)

        pop_weights = balancing_weights(population, features, users, items, args.chunk_size)
        if complete.any():
            fixed = (pop_weights * proxy).sum() / size
            calibrate(correction, corr_opt, features, u, i, signal, size, target,
                      fixed, penalty, args.chunk_size)
            corr_weights = balancing_weights(correction, features, u, i, args.chunk_size)
        correction_by_pair = observed.new_zeros(size)
        correction_by_pair[take] = inv * corr_weights

        pred_opt.zero_grad(set_to_none=True)
        for ou, oi, y, g, w1, w2 in chunks((users, items, rating, residual, pop_weights,
                                             correction_by_pair), args.chunk_size):
            pred = predictor(features.pairs(ou, oi))
            balanced_risk(pred, y, g, w1, w2).sum().backward()
        pred_opt.step()

    return fit(args, data, features, predictor, step)
