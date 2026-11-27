"""Ratings, feature tables and batches for Coat and Yahoo! R3."""
from pathlib import Path

import numpy as np
import torch


DATA_ROOT = Path(__file__).resolve().parents[1] / "datasets"


class Ratings:
    def __init__(self, args):
        self.name = "yahoo" if args.dataset == "yahooR3" else args.dataset
        self.directory = args.data_root / self.name
        self.device = args.device
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Choose --device cpu or install a CUDA build of PyTorch.")
        if not 0 <= args.seed < 2**32:
            raise ValueError("--seed must be in the range 0 to 2**32 - 1")
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        self.rng = np.random.RandomState(args.seed)
        ratings = self._read("user.txt")
        random_ratings = self._read("random.txt")
        self.shape = tuple((np.maximum(ratings[:, :2].max(0), random_ratings[:, :2].max(0)) + 1).tolist())
        # Zero denotes missing, one an observed negative, and two an observed positive.
        matrix = np.zeros(self.shape, dtype=np.uint8)
        self.rows, self.cols = ratings[:, 0], ratings[:, 1]
        matrix[self.rows, self.cols] = 1 + (ratings[:, 2] >= 4).astype(np.uint8)
        self.matrix = torch.from_numpy(matrix).to(self.device)
        perm = self.rng.permutation(len(random_ratings))
        end = int(0.05 * len(perm))
        self.validation = random_ratings[perm[:end]]
        self.test = random_ratings[perm[end:]]
        small = self.name == "coat" or args.quick
        self.user_block = args.user_block or (64 if small else 6000)
        self.item_block = args.item_block or (64 if small else 500)
        self.quick = args.quick
        print(f"{self.name} on {self.device}: {self.shape[0]} users, {self.shape[1]} items, "
              f"{len(ratings)} observed, {len(self.validation)} validation, {len(self.test)} test, "
              f"block={self.user_block}x{self.item_block}", flush=True)

    def _read(self, filename):
        path = self.directory / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Use the ratings folder supplied for {self.name}.")
        return np.loadtxt(path, delimiter=",", dtype=np.int32, ndmin=2)

    def blocks(self):
        # Shuffle separately within each user block as in the research scripts.
        count = 0
        for users in torch.randperm(self.shape[0], device=self.device).split(self.user_block):
            for items in torch.randperm(self.shape[1], device=self.device).split(self.item_block):
                cells = self.matrix[users[:, None], items].flatten()
                yield (users.repeat_interleave(len(items)), items.repeat(len(users)),
                       (cells == 2).float(), (cells != 0).float())
                count += 1
                if self.quick and count == 2:
                    return


class Features:
    def __init__(self, users, items, device):
        self.users = torch.as_tensor(users, dtype=torch.float32, device=device)
        self.items = torch.as_tensor(items, dtype=torch.float32, device=device)
        self.eval_users = self.users
        self.eval_items = self.items

    def pairs(self, users, items, evaluation=False):
        u = self.eval_users if evaluation else self.users
        i = self.eval_items if evaluation else self.items
        return torch.cat((u[users], i[items]), dim=-1)


class PairedFeatures(Features):
    """Assign pairs once, then mask both trailing embedding halves in the ordinary source."""
    def __init__(self, data, arrays, fraction, *, complete_evaluation=False):
        if "user_missing" in arrays or "item_missing" in arrays:
            raise ValueError("Pair-level source assignment requires the unmasked MF feature tables.")
        super().__init__(arrays["users"], arrays["items"], data.device)
        if not 0 < fraction < 1:
            raise ValueError("The complete-source fraction must lie strictly between 0 and 1.")
        n_users, n_items = data.shape
        size = n_users * n_items
        observed = data.rows.astype(np.int64) * n_items + data.cols
        full = np.zeros(size, dtype=bool)
        full[observed] = True
        unseen = np.flatnonzero(~full)
        full[:] = False
        # Condition on exposure counts only. Source selection never uses rating values.
        n_observed = round(len(observed) * fraction)
        n_unseen = round(size * fraction) - n_observed
        for ids, count in ((observed, n_observed), (unseen, n_unseen)):
            full[data.rng.choice(ids, count, replace=False)] = True
        self.group = torch.from_numpy(full.reshape(data.shape)).to(data.device)
        self.complete_evaluation = complete_evaluation
        self.shared = torch.tensor(([1.] * 16 + [0.] * 16) * 2, device=data.device)
        print(f"observed complete={n_observed} partial={len(observed)-n_observed}; "
              f"population complete={full.sum()} partial={size-full.sum()}", flush=True)

    def complete(self, users, items):
        return self.group[users, items]

    def partial_view(self, users, items):
        return super().pairs(users, items) * self.shared

    def pairs(self, users, items, evaluation=False):
        x = super().pairs(users, items)
        if evaluation and self.complete_evaluation:
            return x
        return torch.where(self.complete(users, items)[:, None], x, x * self.shared)


def read_features(data, filename="features.npz"):
    path = data.directory / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Use this project's feature table for {data.name}.")
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    return validate_features(data, arrays, path)


def validate_features(data, arrays, path):
    for name, rows in zip(("users", "items"), data.shape):
        if arrays[name].shape != (rows, 32) or not np.isfinite(arrays[name]).all():
            raise ValueError(f"Invalid {name} feature table in {path}")
    return arrays


def chunks(batch, size):
    for start in range(0, len(batch[0]), size):
        yield tuple(v[start:start + size] for v in batch)
