![SCoVOT model overview](assets/Graphic%20Abstract.svg)

# SCoVOT

SCoVOT is a Python package for spatial domain identification and domain correspondence analysis across sampled time points. It combines multi-scale graph encoding, adaptive feature fusion, and relational optimal transport for spatial transcriptomics data.

## Repository

- GitHub: https://github.com/weic74285-pixel/SCoVOT
- Authors: [software citation metadata](CITATION.cff)
- Contact: [GitHub Issues](https://github.com/weic74285-pixel/SCoVOT/issues)

## Data Sources

The experiments in this project use public spatial transcriptomics datasets from the following official sources:

1. Retinal degeneration
   - GEO dataset: [GSE248517](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE248517)

2. Chicken Heart development
   - GEO dataset: [GSE149457](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149457)

3. DSS-induced colitis and recovery
   - GEO dataset: [GSE245274](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245274)

4. Spinal cord injury
   - GEO dataset: [GSE234774](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE234774)

Dataset-specific preprocessing, feature panels, and reference annotations are described in the [data preparation notes](docs/data.md).

## Official Documentation

- [Installation and dependencies](docs/installation.md)
- [Input format](docs/input_contract.md)
- [Data preparation](docs/data.md)
- [Model implementation](docs/model.md)
- [Clustering and evaluation](docs/evaluation.md)
- [Reproducibility settings](docs/reproducibility.md)

## Demo Notebooks

Each dataset has one SCoVOT example notebook. The notebooks cover the prepared input, SCoVOT training, saved outputs, and the corresponding evaluation or downstream analysis.

1. [Retinal degeneration](examples/Retina.ipynb)
   - Primary specimen set, SVG input: 682 spots and 1,730 genes.
   - Recorded mean ARI / AMI / Homogeneity: **0.786887 / 0.792022 / 0.793817**.

2. [Chicken Heart development](examples/ChickenHeart.ipynb)
   - Four developmental stages: 6,596 spots and 2,771 genes.
   - Recorded mean ARI / AMI / Homogeneity: **0.602899 / 0.638551 / 0.639788**.

3. [DSS colitis and recovery](examples/DSSColitis.ipynb)
   - Four timepoints: 13,159 spots and 3,000 genes.
   - Recorded mean ARI / AMI / Homogeneity: **0.467202 / 0.635356 / 0.703313**.

4. [Spinal cord injury](examples/SpinalCord.ipynb)
   - One replicate block across three stages: 2,520 spots and 3,000 genes.
   - Spatial domains, domain composition, and post-fit temporal correspondence.

Each notebook shows the outputs of a 100-epoch SCoVOT run started from scratch, including the loss summary and spatial domain plots. The three annotated examples also report clustering scores, with the study results shown alongside for comparison. The spinal cord example reports domain composition and transport between consecutive stages. To reproduce a run, set the prepared-input paths in the first cell and choose a fresh output directory.

## Contents

This repository includes:

- the core package code in `src/scovot/`
- training configurations in `configs/`
- one SCoVOT example notebook per dataset in `examples/`
- a small synthetic-data helper and expected Chicken Heart metrics for validation
- native transport build and result-validation scripts in `scripts/`
- installation, model, and evaluation documentation in `docs/`
- tests in `tests/`
- packaging metadata in `pyproject.toml`

The SCoVOT model overview is included in `assets/`. Large datasets, trained weights, manuscript files, and other manuscript figures are not bundled in the repository.

## Installation

Create a clean Python environment first:

```bash
conda create -n scovot python=3.10.4 pip
conda activate scovot
```

Install PyTorch and the matching PyG extensions for CUDA 12.1:

```bash
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-pyg-cu121.txt
```

Then install the package and build the native transport backend:

```bash
python -m pip install -e ".[train]"
python scripts/build_ot.py
```

The native backend requires Linux and a C++ compiler. CPU installation instructions and recorded dependency versions are provided in the [installation documentation](docs/installation.md).

## Notes

- Training reads prepared expression from `X`, raw counts from `layers["counts"]`, timepoint identifiers from `obs["timepoint"]`, and coordinates from `obsm["spatial"]`.
- The generic preprocessing command performs full-library normalization followed by `log1p` and optional selection of a supplied gene list. Use the documented dataset-specific preparation for study comparisons.
- Reference labels are supplied separately to evaluation. Training cluster counts and evaluation cluster counts are independent settings.
- `torch-geometric` and its native extensions must match the installed PyTorch and CUDA versions.
- Default training uses seed 1993, 100 epochs, float64 arithmetic, and two CPU threads. See [reproducibility settings](docs/reproducibility.md) and [release verification](docs/verification.md).
- `python -m scovot` supports the same commands as `scovot`.

## Minimal Usage

Train SCoVOT on a prepared input with the selected dataset configuration:

```bash
scovot train -i data/prepared.h5ad -o results/run \
  --config configs/chicken_heart.yaml --device cuda:0 --save-model
```

The four dataset notebooks above provide their complete training, evaluation, and output-inspection commands. Command-line help is also available:

```bash
scovot train --help
scovot evaluate --help
```

## Citation

If this repository supports your research, please cite the software using [CITATION.cff](CITATION.cff).

Wei Cheng, Xiang Ao, Chunyang Meng, Yanbing Xiao, Anping Xiong, and Yi Jiang. SCoVOT. GitHub repository. https://github.com/weic74285-pixel/SCoVOT

The source code is distributed under the [MIT License](LICENSE). Third-party notices are provided in [NOTICE](NOTICE).
