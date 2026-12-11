"""Direct per-timepoint KMeans evaluation with external reference labels."""

from pathlib import Path
from numbers import Integral

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, homogeneity_score

from .data import get_timepoint_order


def evaluate_embeddings(
    latent_adata: ad.AnnData | str | Path,
    reference_csv: str | Path,
    clusters: list[int],
    output_csv: str | Path | None = None,
    predictions_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Evaluate explicit cluster counts; labels never determine K or features.

    Cluster counts correspond to ascending numeric timepoints, or the declared
    categorical order for named periods. Reference rows are joined by spot ID,
    then their timepoints must agree with the latent metadata in latent order.
    The AVG row is an equal-timepoint mean, not a spot-weighted mean.
    """
    destinations = [Path(path) for path in (output_csv, predictions_csv) if path is not None]
    if len(destinations) == 2 and destinations[0].resolve() == destinations[1].resolve():
        raise ValueError("Metrics and predictions must use different output paths")
    for path in destinations:
        if path.exists():
            raise FileExistsError(f"Preserve existing file: {path}")
    latent = ad.read_h5ad(latent_adata) if isinstance(latent_adata, (str, Path)) else latent_adata
    if not latent.obs_names.is_unique:
        raise ValueError("Latent obs_names must be unique spot identifiers")
    if "timepoint" not in latent.obs:
        raise ValueError("Latent data is missing obs['timepoint']")
    series = latent.obs["timepoint"]
    periods = get_timepoint_order(series)
    if pd.api.types.is_numeric_dtype(pd.Index(periods).dtype):
        periods = sorted(periods)
    if not periods:
        raise ValueError("Latent data must contain at least one timepoint")
    if len(clusters) != len(periods):
        raise ValueError("Provide exactly one explicit cluster count per timepoint")
    if any(not isinstance(k, Integral) or isinstance(k, bool) or k < 1 for k in clusters):
        raise ValueError("Cluster counts must be positive integers")
    x = latent.X.toarray() if sparse.issparse(latent.X) else np.asarray(latent.X)
    if x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError("Latent features must be finite with at least one dimension")
    reference = pd.read_csv(reference_csv, dtype={"spot_id": str})
    required = {"spot_id", "timepoint", "reference_region"}
    if not required.issubset(reference.columns):
        raise ValueError("Reference CSV requires spot_id, timepoint and reference_region")
    if reference[list(required)].isna().any().any():
        raise ValueError("Reference identifiers, timepoints and labels cannot be missing")
    if reference.spot_id.duplicated().any():
        raise ValueError("Reference spot_id values must be unique")
    reference = reference.set_index("spot_id")
    if set(reference.index) != set(latent.obs_names):
        raise ValueError("Reference and latent spots must match exactly one-to-one")
    reference = reference.loc[latent.obs_names]
    timepoints = series.to_numpy()
    if not np.array_equal(reference.timepoint.to_numpy(), timepoints):
        raise ValueError("Reference timepoint metadata does not match latent spot order")
    rows = []
    predictions = np.empty(latent.n_obs, dtype=np.int64)
    for period, k in zip(periods, clusters):
        mask = timepoints == period
        if k > mask.sum():
            raise ValueError(f"Cluster count {k} exceeds spot count at timepoint {period}")
        truth = reference.loc[mask, "reference_region"].astype(str).to_numpy()
        prediction = KMeans(
            n_clusters=k, random_state=1993, n_init=10,
            init="k-means++", algorithm="lloyd",
        ).fit_predict(x[mask])
        predictions[mask] = prediction
        rows.append({
            "timepoint": period, "spots": int(mask.sum()), "n_clusters": k,
            "ARI": adjusted_rand_score(truth, prediction),
            "AMI": adjusted_mutual_info_score(truth, prediction),
            "Homogeneity": homogeneity_score(truth, prediction),
        })
    scores = pd.DataFrame(rows)
    means = scores[["ARI", "AMI", "Homogeneity"]].mean().to_dict()
    scores = pd.concat([scores, pd.DataFrame([{
        "timepoint": "AVG", "spots": latent.n_obs, "n_clusters": "", **means,
    }])], ignore_index=True)
    if output_csv is not None:
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(path, index=False)
    if predictions_csv is not None:
        path = Path(predictions_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "spot_id": latent.obs_names, "timepoint": timepoints,
            "predicted_cluster": predictions,
        }).to_csv(path, index=False)
    return scores
