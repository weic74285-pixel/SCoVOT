"""Input preparation and the training-data boundary, independent of PyTorch."""

from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def get_timepoint_order(timepoints: pd.Series) -> list:
    """Use declared categories, or ascending numeric timepoints, without moving rows."""
    if timepoints.isna().any():
        raise ValueError("obs['timepoint'] contains missing values")
    if isinstance(timepoints.dtype, pd.CategoricalDtype):
        return timepoints.cat.remove_unused_categories().cat.categories.tolist()
    if pd.api.types.is_numeric_dtype(timepoints.dtype):
        if not np.isfinite(timepoints.to_numpy()).all():
            raise ValueError("obs['timepoint'] must contain finite values")
        return sorted(timepoints.unique().tolist())
    raise ValueError(
        "Non-numeric timepoints require a pandas categorical with explicitly "
        "ordered chronological categories; no order is inferred from names"
    )


def _validate_metadata(adata: ad.AnnData) -> None:
    if not adata.obs_names.is_unique:
        raise ValueError("obs_names must be unique spot identifiers")
    if not adata.var_names.is_unique:
        raise ValueError("var_names must be unique gene identifiers")
    if adata.n_vars == 0 or adata.n_obs == 0:
        raise ValueError("The expression matrix must contain spots and genes")
    if "timepoint" not in adata.obs:
        raise ValueError("Missing obs['timepoint']")
    if "spatial" not in adata.obsm:
        raise ValueError("Missing obsm['spatial']")
    xy = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    if xy.shape != (adata.n_obs, 2) or not np.isfinite(xy).all():
        raise ValueError("obsm['spatial'] must be a finite N-by-2 coordinate matrix")


def _counts_matrix(value) -> sparse.csr_matrix:
    counts = sparse.csr_matrix(value)
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0):
        raise ValueError("Raw counts must be finite and nonnegative")
    if np.any(counts.data != np.floor(counts.data)):
        raise ValueError("Raw counts must contain integer-valued measurements")
    return counts


def validate_training_data(adata: ad.AnnData, config: Mapping) -> ad.AnnData:
    """Validate once, then normalize representations in place for the trainer.

    ``X`` becomes a dense float64 array, including for sparse inputs. The raw
    count layer becomes CSR. Spot/gene order, feature values and coordinates
    are preserved. Read the resulting categorical timepoint categories to
    construct ``model_config['timepoints']`` in the same order as one-hot codes.
    """
    _validate_metadata(adata)
    order = get_timepoint_order(adata.obs["timepoint"])
    if any(not str(tp) or "." in str(tp) for tp in order):
        raise ValueError(
            "Training timepoint names become checkpoint module keys and must "
            "be nonempty and contain no '.'. Use integer period IDs or valid "
            "categorical names, retaining biological time in a separate obs column."
        )
    if len(order) < 2:
        raise ValueError("Training requires at least two timepoints")
    sizes = adata.obs["timepoint"].value_counts()
    if any(sizes[tp] <= config["max_neighbors"] for tp in order):
        raise ValueError("Every timepoint must contain more spots than max_neighbors")
    if "spatial_graph_neighbors" in config:
        neighbors = config["spatial_graph_neighbors"]
        if (isinstance(neighbors, bool) or not isinstance(neighbors, Integral)
                or not 0 < neighbors <= config["max_neighbors"]
                or neighbors >= min(sizes[tp] for tp in order)):
            raise ValueError(
                "spatial_graph_neighbors must be a positive integer no larger than "
                "max_neighbors and smaller than every timepoint's spot count"
            )
    inducing = config["inducing_point_nums"]
    if not len(order) <= inducing <= adata.n_obs:
        raise ValueError("inducing_point_nums must be between the timepoint count and N")
    if config["z_dim"] <= 0 or config["z_dim"] % 2:
        raise ValueError("z_dim must be a positive even integer")
    if "counts" not in adata.layers:
        raise ValueError("Missing layers['counts'] with raw selected-gene counts")
    counts = _counts_matrix(adata.layers["counts"])
    x = adata.X.toarray() if sparse.issparse(adata.X) else adata.X
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("X must contain finite expression features")
    adata.X = x
    adata.layers["counts"] = counts
    adata.obs["timepoint"] = pd.Categorical(
        adata.obs["timepoint"], categories=order, ordered=True
    )
    return adata


def prepare_data(
    input_path: str | Path,
    output_path: str | Path,
    genes_file: str | Path | None = None,
    target_sum: float = 10000,
    mode: str = "lognorm",
) -> ad.AnnData:
    """Prepare an H5AD using explicit genes and full-library normalization.

    ``lognorm`` reads raw counts from ``layers['counts']`` when present, or X
    otherwise. It normalizes the complete library, applies log1p, then selects
    genes. ``prepared`` preserves X and requires a raw count layer. This does
    not select HVGs/SVGs or append any observation metadata to the features.
    """
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Preserve existing file: {output_path}")
    if mode not in {"lognorm", "prepared"}:
        raise ValueError("mode must be 'lognorm' or 'prepared'")
    adata = ad.read_h5ad(input_path)
    _validate_metadata(adata)
    if mode == "prepared" and "counts" not in adata.layers:
        raise ValueError("prepared mode requires layers['counts']; X is already prepared")
    counts = _counts_matrix(adata.layers.get("counts", adata.X))
    if genes_file is None:
        indices = np.arange(adata.n_vars)
    else:
        genes = [line.strip() for line in Path(genes_file).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if not genes or len(set(genes)) != len(genes):
            raise ValueError("The gene list must contain unique, nonempty gene identifiers")
        indices = adata.var_names.get_indexer(genes)
        if np.any(indices < 0):
            missing = [gene for gene, index in zip(genes, indices) if index < 0]
            raise ValueError(f"Requested genes are absent from var_names: {missing}")
    if mode == "lognorm":
        if not np.isfinite(target_sum) or target_sum <= 0:
            raise ValueError("target_sum must be positive and finite")
        libraries = np.asarray(counts.sum(axis=1)).ravel()
        if np.any(libraries == 0):
            raise ValueError("Full-library normalization requires positive counts per spot")
        normalized = counts.astype(np.float64).multiply(target_sum / libraries[:, None]).tocsr()
        normalized.data = np.log1p(normalized.data)
        x = normalized[:, indices].toarray()
    else:
        selected = adata.X[:, indices]
        x = selected.toarray() if sparse.issparse(selected) else np.asarray(selected)
        x = np.asarray(x, dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError("Prepared X must contain finite expression features")
    result = adata[:, indices].copy()
    result.X = x
    result.layers["counts"] = counts[:, indices].tocsr()
    result.uns["scovot_preprocessing"] = {"mode": mode}
    if mode == "lognorm":
        result.uns["scovot_preprocessing"]["target_sum"] = float(target_sum)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output_path)
    return result
