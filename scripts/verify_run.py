"""Check training artifacts without altering the input or saved results."""
import argparse
import json
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--reference-metrics", type=Path)
    args = parser.parse_args()
    latent = anndata.read_h5ad(args.run / "latent.h5ad")
    source = anndata.read_h5ad(args.input, backed="r")
    try:
        assert latent.obs_names.is_unique and source.obs_names.is_unique
        assert set(latent.obs_names) == set(source.obs_names), "Spot identities differ"
        order = source.obs_names.get_indexer(latent.obs_names)
        assert np.array_equal(latent.obs.timepoint.to_numpy(), source.obs.iloc[order].timepoint.to_numpy())
        assert np.array_equal(latent.obsm["spatial"], source.obsm["spatial"][order])
        assert np.isfinite(latent.X).all(), "Non-finite embedding"
        loss = pd.read_csv(args.run / "loss.csv", index_col=0)
        assert len(loss) == args.epochs and list(loss.index) == list(range(args.epochs))
        assert np.isfinite(loss.to_numpy()).all(), "Non-finite loss"
        manifest = json.loads((args.run / "run_manifest.json").read_text())
        assert latent.n_vars == manifest["configuration"]["z_dim"]
        checkpoint = args.run / "scovot_model.pth"
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert state and all(torch.isfinite(v).all().item() for v in state.values())
        if args.reference_metrics:
            if not args.metrics:
                parser.error("--reference-metrics requires --metrics")
            columns = ["ARI", "AMI", "Homogeneity"]
            actual = pd.read_csv(args.metrics)
            expected = pd.read_csv(args.reference_metrics)
            assert actual.timepoint.astype(str).tolist() == expected.timepoint.astype(str).tolist()
            np.testing.assert_allclose(actual[columns], expected[columns], rtol=0, atol=1e-12)
        print(json.dumps({"verified": True, "epochs": len(loss), "latent_shape": list(latent.shape)}))
    finally:
        source.file.close()


if __name__ == "__main__":
    main()
