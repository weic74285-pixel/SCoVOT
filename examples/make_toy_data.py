"""Create small synthetic count data; these are not manuscript source data."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def make_toy_data(output: str | Path, reference: str | Path | None = None, spots_per_timepoint: int = 48) -> ad.AnnData:
    output = Path(output)
    reference = Path(reference) if reference is not None else None
    if reference is not None and output.resolve() == reference.resolve():
        raise ValueError("Toy data and reference must use different output paths")
    for path in [output, *([reference] if reference is not None else [])]:
        if path.exists():
            raise FileExistsError(f"Preserve existing file: {path}")
    if spots_per_timepoint < 40:
        raise ValueError("Use at least 40 spots per timepoint for the default graph settings")
    rng = np.random.default_rng(1993)
    xy, counts, regions = [], [], []
    for timepoint in range(2):
        positions = rng.uniform(0, 10, size=(spots_per_timepoint, 2))
        domain = positions[:, 0] > 5
        rates = np.full((spots_per_timepoint, 12), 2.0)
        rates[~domain, :6] += 8
        rates[domain, 6:] += 8
        rates += timepoint * 0.5
        xy.append(positions)
        counts.append(rng.poisson(rates) + 1)
        regions.extend(np.where(domain, "right", "left"))
    periods = np.repeat([0, 1], spots_per_timepoint)
    ids = [f"toy_t{t}_s{i:03}" for t in range(2) for i in range(spots_per_timepoint)]
    result = ad.AnnData(
        sparse.csr_matrix(np.vstack(counts)),
        obs=pd.DataFrame({"timepoint": periods, "batch_names": periods.astype(str)}, index=ids),
        var=pd.DataFrame(index=[f"toy_gene_{i:02}" for i in range(12)]),
    )
    result.obsm["spatial"] = np.vstack(xy)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_h5ad(output)
    if reference is not None:
        reference.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"spot_id": ids, "timepoint": periods, "reference_region": regions}).to_csv(reference, index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="Raw-count H5AD destination")
    parser.add_argument("--reference", help="Optional external reference CSV destination")
    parser.add_argument("--spots-per-timepoint", type=int, default=48)
    args = parser.parse_args()
    result = make_toy_data(args.output, args.reference, args.spots_per_timepoint)
    print(f"Wrote synthetic data with {result.n_obs} spots, {result.n_vars} genes and 2 timepoints")


if __name__ == "__main__":
    main()
