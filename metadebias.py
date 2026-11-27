"""Conference bi-level MetaDebias and the journal extension's joint multi-task estimator."""
import torch
from torch import nn
from torch.nn import functional as F

from utils.data_loader import Features, PairedFeatures, chunks, read_features
from utils.training import fit


def load_inputs(data, protocol):
    arrays = read_features(data)
    if protocol == "mtl":
        return PairedFeatures(data, arrays, 0.5, complete_evaluation=True)
    return ConferenceFeatures(data, arrays)


class ConferenceFeatures(Features):
    """Appendix A.3 and MetaDebias0: a pair is complete if both entities are unmasked."""
    def __init__(self, data, arrays):
        super().__init__(arrays["users"], arrays["items"], data.device)
        self.user_mask, self.item_mask = [
            torch.tensor(data.rng.binomial(1, .293, n).astype(bool), device=data.device)
            for n in data.shape
        ]
        self.users = self.eval_users.clone()
        self.items = self.eval_items.clone()
        self.users[self.user_mask, 16:] = 0
        self.items[self.item_mask, 16:] = 0
        rows = torch.as_tensor(data.rows, device=data.device)
        cols = torch.as_tensor(data.cols, device=data.device)
        n = int(self.complete(rows, cols).sum())
        print(f"conference entity masks: observed complete={n} partial={len(rows)-n}", flush=True)

    def complete(self, users, items):
        return ~(self.user_mask[users] | self.item_mask[items])


class Head(nn.Module):
    def __init__(self, grouped=False):
        super().__init__()
        self.hidden = nn.Linear(64, 32)
        self.output = nn.Linear(32, 1)
        self.other = nn.Linear(32, 1) if grouped else None
        for layer in (self.hidden, self.output, self.other):
            if layer is not None:
                nn.init.kaiming_normal_(layer.weight, mode="fan_out")

    def forward(self, x, group=None):
        h = F.relu(self.hidden(x))
        score = self.output(h).squeeze(-1)
        if self.other is not None:
            score = torch.where(group, self.other(h).squeeze(-1), score)
        return torch.sigmoid(score)

    def weights(self):
        weights = (self.hidden.weight, self.output.weight)
        return weights if self.other is None else (*weights, self.other.weight)


def virtual_forward(x, weights, group=None):
    # MetaLinear in the source uses weight-only affine maps on virtual steps.
    h = F.relu(F.linear(x, weights[0]))
    score = F.linear(h, weights[1]).squeeze(-1)
    if group is not None:
        score = torch.where(group, F.linear(h, weights[2]).squeeze(-1), score)
    return torch.sigmoid(score)


# Optimizer entries follow predictor, exposure, observed error, population error and bias.
OPTIMIZERS = {
    "bilevel": {
        "coat": [(.001, 1e-7), (.001, 5e-4), (.005, 1e-5), (.001, 1e-5), (.001, 1e-5)],
        "yahoo": [(.001, 3e-5), (.001, 1e-6), (.0001, 5e-6), (.05, 1e-6), (.005, 1e-6)],
    },
    "mtl": {
        "coat": [(.001, 1e-4), (.005, 1e-4), (.001, 1e-5), (.001, 1e-5), (.001, 1e-5)],
        "yahoo": [(.01, 3e-5), (.001, 1e-6), (.001, 5e-6), (.05, 1e-6), (.01, 1e-6)],
    },
}


def make_heads(data, variant):
    rates = OPTIMIZERS[variant][data.name]
    heads = [Head(grouped=g).to(data.device) for g in (False, True, True, False, False)]
    opts = [torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
            for head, (lr, wd) in zip(heads, rates)]
    return heads, opts


def training_views(batch, features, size):
    for users, items, rating, observed in chunks(batch, size):
        yield features.pairs(users, items), features.complete(users, items), rating, observed


def train_mtl(args, data, features):
    (pred, pi, m, e, eta), optimizers = make_heads(data, "mtl")
    a, b, c, d = (.05, .05, .5, 1.) if data.name == "coat" else (1., .5, .05, 1.)

    def step(*batch):
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        for x, group, rating, observed in training_views(batch, features, args.chunk_size):
            p = pi(x, group)
            observed_error = observed * (rating - pred(x)).square()
            m_hat, population_error = m(x, group), e(x)
            adjusted = population_error + (~group).float() * (1 - 2 * eta(x))
            loss = (population_error + a * F.binary_cross_entropy(p, observed, reduction="none")
                    + b * (observed_error - m_hat).square() + c * (m_hat - adjusted * p).square()
                    + d * (observed_error - m_hat - adjusted * (observed - p)).square())
            (loss.sum() / len(batch[0])).backward()
        for opt in optimizers:
            opt.step()

    return fit(args, data, features, pred, step)


def accumulated_gradients(parts, objective, parameters, count):
    total = [torch.zeros_like(w) for w in parameters]
    for view in parts():
        value = objective(*view) / count
        for dest, grad in zip(total, torch.autograd.grad(value, parameters)):
            dest.add_(grad.detach())
    return total


def train(args, data, features):
    (pred, pi, m, e, eta), (pred_opt, pi_opt, m_opt, e_opt, eta_opt) = make_heads(data, "bilevel")
    m_rate, e_rate = [pair[0] for pair in OPTIMIZERS["bilevel"][data.name][2:4]]
    best, stale = float("inf"), 0
    for epoch in range(1, (1 if args.quick else args.pretrain_epochs) + 1):
        total, count = 0., 0
        for batch in data.blocks():
            pi_opt.zero_grad(set_to_none=True)
            for x, group, _, observed in training_views(batch, features, args.chunk_size):
                loss = F.binary_cross_entropy(pi(x, group), observed, reduction="sum")
                (loss / len(batch[0])).backward()
                total += loss.item()
                count += len(observed)
            pi_opt.step()
        mean = total / count
        print(f"propensity_epoch={epoch} BCE={mean:.6f}", flush=True)
        if mean < best:
            best, stale = mean, 0
        else:
            stale += 1
            if stale >= 6:
                break
    pi.requires_grad_(False)

    def step(*batch):
        n = len(batch[0])
        def parts():
            return training_views(batch, features, args.chunk_size)
        mw, ew = m.weights(), e.weights()
        theta = tuple(pred.parameters())

        def m_loss(x, group, y, o):
            error = o * (y - pred(x)).square()
            return (error - virtual_forward(x, mw, group)).square().sum()

        def virtual_step(weights, gradients, rate):
            return tuple((w - rate * g).detach().requires_grad_() for w, g in zip(weights, gradients))

        next_m = virtual_step(mw, accumulated_gradients(parts, m_loss, mw, n), m_rate)

        def e_loss(x, group, y, o):
            error = o * (y - pred(x)).square()
            adjusted = virtual_forward(x, ew) + (~group).float() * (1 - 2 * virtual_forward(x, eta.weights()))
            res = error - virtual_forward(x, next_m, group) - adjusted * (o - pi(x, group))
            return res.square().sum()

        next_e = virtual_step(ew, accumulated_gradients(parts, e_loss, ew, n), e_rate)

        def risk(x, group, y, o):
            return virtual_forward(x, next_e).sum()

        outer = accumulated_gradients(parts, risk, next_e, n)

        # Reverse the two full-block virtual steps. Mixed Hessian-vector products
        # can be summed by chunk while preserving the original optimizer updates.
        def vector_product(loss_fn, weights, adjoint, rate):
            def product(*view):
                grads = torch.autograd.grad(loss_fn(*view), weights, create_graph=True)
                return -rate * sum((g * v).sum() for g, v in zip(grads, adjoint))
            return product

        e_vjp = vector_product(e_loss, ew, outer, e_rate)
        direct = accumulated_gradients(parts, e_vjp, theta + next_m, n)
        m_vjp = vector_product(m_loss, mw, direct[len(theta):], m_rate)
        through_m = accumulated_gradients(parts, m_vjp, theta, n)
        pred_opt.zero_grad(set_to_none=True)
        for w, g, extra in zip(theta, direct, through_m):
            w.grad = g + extra
        pred_opt.step()

        m_opt.zero_grad(set_to_none=True)
        for x, group, y, o in parts():
            err = o * (y - pred(x).detach()).square()
            ((err - m(x, group)).square().sum() / n).backward()
        m_opt.step()
        e_opt.zero_grad(set_to_none=True)
        eta_opt.zero_grad(set_to_none=True)
        for x, group, y, o in parts():
            err = o * (y - pred(x).detach()).square()
            adjustment = e(x) + (~group).float() * (1 - 2 * eta(x))
            residual = err - m(x, group).detach() - adjustment * (o - pi(x, group))
            (residual.square().sum() / n).backward()
        e_opt.step()
        eta_opt.step()

    return fit(args, data, features, pred, step)
