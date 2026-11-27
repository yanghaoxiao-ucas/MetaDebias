"""Experiment arguments, model construction, training and seed aggregation."""
import argparse
import csv
from pathlib import Path

import numpy as np
from torch import nn

from .data_loader import DATA_ROOT
from .metrics import evaluate, metrics_text


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def make_parser(title, methods):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--method", choices=methods, default=methods[0])
    parser.add_argument("--dataset", choices=("coat", "yahoo", "yahooR3"), default="coat")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="directory containing coat/ and yahoo/")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=0)
    seeds.add_argument("--rq1", action="store_true", help="run paired seeds 0 through 9 and report mean and population SD")
    parser.add_argument("--output", type=Path, help="write per-seed test metrics and their summary to CSV")
    parser.add_argument("--chunk-size", type=positive_int, default=8192,
                        help="maximum pairs per model forward/backward pass within an optimizer block")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=positive_int, default=500)
    parser.add_argument("--patience", type=positive_int, default=60)
    parser.add_argument("--user-block", type=positive_int)
    parser.add_argument("--item-block", type=positive_int)
    parser.add_argument("--threads", type=positive_int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--quick", action="store_true",
                        help="one epoch, at most two training blocks, full held-out evaluation")
    return parser


def network(hidden, device):
    return nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, 1),
                         nn.Sigmoid(), nn.Flatten(start_dim=0)).to(device)


def fit(args, data, features, predictor, step):
    best_auc, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, (1 if args.quick else args.epochs) + 1):
        predictor.train()
        updates = 0
        for batch in data.blocks():
            if step(*batch) is not False:
                updates += 1
        if not updates:
            raise ValueError("No eligible training blocks. Increase --user-block or --item-block.")
        predictor.eval()
        validation = evaluate(predictor, features, data.validation)
        print(f"epoch={epoch} updates={updates} validation {metrics_text(validation)}", flush=True)
        if validation["AUC"] > best_auc:
            best_epoch, best_auc = epoch, validation["AUC"]
            best_state = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
        if epoch - best_epoch >= args.patience:
            break
    predictor.load_state_dict(best_state)
    predictor.eval()
    result = evaluate(predictor, features, data.test, ranking=True)
    print(f"best_epoch={best_epoch} test {metrics_text(result)}", flush=True)
    return result


def run_seeds(args, run):
    results = []
    for seed in (range(10) if args.rq1 else [args.seed]):
        args.seed = seed
        print(f"method={args.method} seed={seed} quick={args.quick}", flush=True)
        results.append({"run": str(seed), **run(args)})
    keys = list(results[0])[1:]
    if args.rq1:
        for name, statistic in (("mean", np.mean), ("sd", np.std)):
            row = {k: float(statistic([r[k] for r in results[:10]])) for k in keys}
            print(f"{name} {metrics_text(row)}", flush=True)
            results.append({"run": name, **row})
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["method", "dataset", "quick", "run", *keys])
            writer.writeheader()
            for row in results:
                writer.writerow({"method": args.method, "dataset": args.dataset, "quick": args.quick, **row})
