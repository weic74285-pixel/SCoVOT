# SCoVOT

SCoVOT identifies spatial domains across sampled time points by combining expression and spatial context with relational optimal transport. It uses residual multi-scale GraphSAGE, variance-conditioned residual fusion, and coherence-weighted fused unbalanced Gromov–Wasserstein transport (FUGW).

## Installation

The recorded training environment uses Linux, Python 3.10.4, PyTorch 2.5.0 with CUDA 12.1, and PyG 2.5.3. Create a separate environment; installation does not require changing an existing research environment.

From this repository directory:

```bash
conda create -n scovot python=3.10.4 pip
conda activate scovot
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-pyg-cu121.txt
python -m pip install -e ".[train]"
python scripts/build_ot.py
scovot --help
```

The native transport backend requires a C++ compiler. The `train` extra installs the Python training stack; the separate PyG wheel file supplies matching native extensions. For CPU installation, environment details, and official wheel sources, see [installation](docs/installation.md).

## Quick start with synthetic data

This example checks the workflow on synthetic data; it is not a biological benchmark. Each output path must be new.

```bash
python examples/make_toy_data.py --output data/toy_raw.h5ad --reference data/toy_labels.csv
scovot preprocess -i data/toy_raw.h5ad -o data/toy_prepared.h5ad
scovot train -i data/toy_prepared.h5ad -o results/toy --config configs/toy.yaml --device cuda:0 --save-model
scovot evaluate -i results/toy/latent.h5ad --labels data/toy_labels.csv --clusters 3,3 -o results/toy_metrics.csv
```

Use `--device cpu` when CUDA is unavailable. `python -m scovot` supports the same commands as `scovot`. Help, preprocessing, and evaluation can be used without installing PyTorch.

## Run on prepared study data

Prepare an AnnData file with expression in `X`, raw counts in `layers["counts"]`, chronological `obs["timepoint"]`, and two-dimensional coordinates in `obsm["spatial"]`. Spot and gene identifiers must be unique. See the [input contract](docs/input_contract.md) and [dataset preparation notes](docs/data.md).

```bash
scovot train --config configs/chicken_heart.yaml -i data/prepared_chicken.h5ad -o results/chicken_heart --device cuda:0 --threads 2 --save-model
scovot evaluate -i results/chicken_heart/latent.h5ad --labels data/chicken_labels.csv --clusters 5,7,7,6 -o results/chicken_metrics.csv --predictions results/chicken_predictions.csv
python scripts/verify_run.py --run results/chicken_heart --input data/prepared_chicken.h5ad --epochs 100 --metrics results/chicken_metrics.csv --reference-metrics examples/chicken_heart_expected_metrics.csv
```

The reference CSV contains `spot_id`, `timepoint`, and `reference_region`. Labels are supplied only to evaluation. Training uses ten cluster centers per time point by default; evaluation cluster counts are separate, explicit inputs. The Chicken Heart example evaluates days 4, 7, 10, and 14 with 5, 7, 7, and 6 clusters, respectively.

`preprocess --mode lognorm` normalizes the complete count library, applies `log1p`, and then selects an optional supplied gene panel. It does not reproduce every dataset-specific pipeline. In particular, study SVG inputs use fixed gene lists and their documented normalization/scaling. Use the corresponding prepared H5AD for comparison with a recorded study run.

## Model

- **Spatial context:** three mean-GraphSAGE layers combine residual connections with learned layer weights.
- **Expression representation:** a sparse variational Gaussian process provides a spatially informed expression mean and variance.
- **Adaptive feature fusion:** a gate uses the two means and log variances to correct both branch means; their concatenation forms the latent representation. Decoder sampling retains the original branch variances.
- **Temporal correspondence:** FUGW combines cluster-center feature differences and within-section relative spatial geometry. A coherence weight controls the geometry term. The solved transport plan is fixed during the corresponding alignment-loss update.

The method supports unequal numbers of spots across time points because transport is computed between cluster centers. A default ten-center configuration produces a 10 × 10 plan for each adjacent pair. The output is a latent representation for spatial-domain clustering; temporal correspondence is not a cell-lineage reconstruction.

See [model details](docs/model.md), [evaluation](docs/evaluation.md), and [reproducibility](docs/reproducibility.md).

The refactoring passed numerical compatibility checks and a new 100-epoch Chicken Heart run with unchanged per-period ARI, AMI, and homogeneity. See the [release verification](docs/verification.md) for settings and measured results.

## Data and release contents

The source release contains code, configuration files, documentation, and tests. It does not include study data, trained weights, manuscript files, or original figures. Public data accessions and the additional prepared-input requirements are listed in [data preparation](docs/data.md).

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_cli.py tests/test_data.py tests/test_evaluation.py
```

These tests cover preprocessing and evaluation without requiring GPU dependencies. See [manual GitHub upload](docs/github_upload.md) for publishing the prepared source directory.

## License and citation

The source is distributed under the [MIT License](LICENSE). It includes code adapted from SpaDOT; the upstream copyright is retained in [NOTICE](NOTICE). Software citation metadata is provided in [CITATION.cff](CITATION.cff).
