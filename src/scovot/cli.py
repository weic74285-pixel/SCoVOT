"""Command-line interface; help and version do not import PyTorch."""
import argparse


def build_parser():
    from . import __version__

    parser = argparse.ArgumentParser(prog="scovot", description="SCoVOT spatial and temporal domain analysis")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="Train from a prepared H5AD file")
    training.add_argument("-i", "--data", required=True)
    training.add_argument("-o", "--output-dir", "--output_dir", dest="output_dir", required=True)
    training.add_argument("--config", help="YAML configuration; defaults to the packaged benchmark settings")
    training.add_argument("--device", default="cuda:0")
    training.add_argument("--threads", type=int, default=2)
    training.add_argument("--prefix", default="")
    training.add_argument("--save-model", "--save_model", dest="save_model", action="store_true")

    preprocessing = commands.add_parser("preprocess", help="Prepare expression using an explicit gene panel")
    preprocessing.add_argument("-i", "--data", required=True)
    preprocessing.add_argument("-o", "--output", required=True, help="New H5AD output file")
    preprocessing.add_argument("--genes", help="One gene identifier per line, in output order")
    preprocessing.add_argument("--mode", choices=["lognorm", "prepared"], default="lognorm")
    preprocessing.add_argument("--target-sum", type=float, default=10000)

    evaluation = commands.add_parser("evaluate", help="Evaluate each time point with direct KMeans")
    evaluation.add_argument("-i", "--data", required=True, help="Saved latent.h5ad")
    evaluation.add_argument("--labels", required=True, help="Separate reference CSV")
    evaluation.add_argument("--clusters", required=True, help="Explicit cluster counts in temporal order, e.g. 5,7,7,6")
    evaluation.add_argument("-o", "--output", required=True, help="Metrics CSV")
    evaluation.add_argument("--predictions", help="Optional per-spot cluster CSV")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        from .train import train
        train(args)
    elif args.command == "preprocess":
        from .data import prepare_data
        prepare_data(args.data, args.output, args.genes, args.target_sum, args.mode)
    elif args.command == "evaluate":
        try:
            clusters = [int(k) for k in args.clusters.split(",")]
        except ValueError:
            parser.error("--clusters must be comma-separated integers")
        import os
        os.environ["OMP_NUM_THREADS"] = "2"
        os.environ["OPENBLAS_NUM_THREADS"] = "2"
        import anndata
        from .evaluation import evaluate_embeddings
        frame = evaluate_embeddings(anndata.read_h5ad(args.data), args.labels, clusters,
                                    args.output, args.predictions)
        print(frame.to_string(index=False))
