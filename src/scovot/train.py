"""Train from prepared AnnData and save the evaluated model representation."""
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
import platform

from .config import load_config
from .runtime import configure_runtime


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def train(args):
    if "/" in args.prefix or "\\" in args.prefix:
        raise ValueError("--prefix must be a filename prefix without path separators.")
    config = load_config(args.config)
    configure_runtime(config["seed"], args.threads)
    import anndata
    import numpy as np
    import torch

    from .data import validate_training_data, get_timepoint_order
    from . import training, utils

    source = Path(args.data).resolve()
    output = Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    adata = validate_training_data(anndata.read_h5ad(source), config)
    config.update(input_dim=adata.n_vars,
                  timepoints=np.asarray(get_timepoint_order(adata.obs["timepoint"])),
                  device=torch.device(args.device), dtype=torch.float64)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "SCoVOT", "python": platform.python_version(),
        "input_sha256": _sha256(source),
        "shape": [adata.n_obs, adata.n_vars],
        "configuration": {k: v for k, v in config.items()
                          if k not in {"device", "dtype", "timepoints"}},
        "timepoints": [str(tp) for tp in config["timepoints"]],
        "device": str(config["device"]), "dtype": str(config["dtype"]),
        "packages": {name: version(name) for name in
                     ["torch", "torch-geometric", "numpy", "scipy",
                      "scikit-learn", "anndata", "scanpy", "POT"]},
        "environment": {name: os.environ.get(name) for name in
                        ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                         "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES"]},
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    utils.set_seed(config["seed"])
    loaders = training.prepare_dataloader(adata, config)
    # The inducing-point writer accepts the original argument contract.
    args.output_dir = str(output)
    utils._save_inducing_points(args, loaders["inducing_points"])
    model, losses = training.train_scovot(loaders, config)
    losses.T.to_csv(output / "loss.csv")
    if args.save_model:
        torch.save(model.state_dict(), output / "scovot_model.pth")
    latent = training.get_latent(model, config, adata, loaders)
    latent.write_h5ad(output / (args.prefix + "latent.h5ad"))
    manifest["completed_epochs"] = len(losses.columns)
    manifest["artifacts_sha256"] = {p.name: _sha256(p) for p in output.iterdir()
                                     if p.is_file() and p.name != "run_manifest.json"}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return model, losses
