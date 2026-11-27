"""Train either MetaDebias estimator or a comparison method."""
import baselines
import metadebias
from utils.data_loader import Ratings
from utils.training import make_parser, positive_int, run_seeds


def run(args):
    data = Ratings(args)
    protocol = "mtl" if args.method == "metadebias-mtl" else (
        args.baseline_protocol if args.method in baselines.METHODS else "bilevel")
    features = metadebias.load_inputs(data, protocol)
    if args.method in baselines.METHODS:
        return baselines.train(args, data, features)
    if protocol == "mtl":
        return metadebias.train_mtl(args, data, features)
    return metadebias.train(args, data, features)


def main():
    parser = make_parser(__doc__, ("metadebias", "metadebias-bilevel", "metadebias-mtl", *baselines.METHODS))
    parser.add_argument("--baseline-protocol", choices=("bilevel", "mtl"), default="bilevel")
    parser.add_argument("--pretrain-epochs", type=positive_int, default=500,
                        help="maximum propensity warm-up epochs for the bi-level estimator")
    run_seeds(parser.parse_args(), run)


if __name__ == "__main__":
    main()
