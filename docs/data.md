# Data preparation and access

Training accepts a prepared AnnData file, not a raw sequencing archive. The complete field requirements and validation behavior are in the [input contract](input_contract.md). Reference labels are supplied separately for evaluation.

## Generic preparation

```bash
scovot preprocess -i data/raw.h5ad -o data/prepared.h5ad --genes data/genes.txt --mode lognorm --target-sum 10000
```

The input must contain original integer counts in `layers["counts"]`, or in `X` if no count layer exists. `lognorm` normalizes each spot using its **complete input count library**, applies `log1p`, and only then selects the optional gene list. The count layer retains untransformed counts for the selected genes. Without `--genes`, all input genes are retained. The command does not infer SVGs or HVGs, scale each time point, align gene names, or create reference annotations.

For a matrix that has already undergone the intended study preprocessing:

```bash
scovot preprocess -i data/study_prepared.h5ad -o data/model_input.h5ad --mode prepared
```

`prepared` retains feature values without further normalization or scaling and requires the corresponding count layer. It preserves signed standardized features. Both modes preserve spot identifiers, coordinates, and temporal metadata, and refuse to overwrite an existing output.

## Study-specific inputs

The study uses distinct input pipelines. Applying the generic default to every dataset does not reproduce those inputs.

| Dataset / condition | Prepared expression used by the study |
| --- | --- |
| Retina, primary and second sample, SVG | Fixed SVG panels (1,730 and 1,279 genes); selected-library normalization to the published pipeline's `1e-4` target sum, `log1p`, and per-time-point scaling |
| Retina, HVG | Full 32,285-gene library normalized to 10,000, `log1p`, then 3,000 batch-aware HVGs; no per-time-point scaling |
| Chicken Heart | Fixed 2,771-gene SVG panel; selected-library normalization to 10,000, `log1p`, and per-time-point scaling |
| DSS colitis | Full 32,285-gene library normalized to 10,000, `log1p`, then 3,000 shared HVGs; no per-time-point scaling |
| Spinal cord injury | Full 25,966-gene source library normalized to 10,000, `log1p`, and a common 3,000-gene HVG panel across nine sections; no per-stage scaling |

The fixed gene panels, selected spot IDs, gene order, count layer, and spatial metadata are part of prepared-input provenance. This code release does not include those prepared study files or the fixed SVG lists. Downloading the raw accession alone does not supply the exact archived model input. Retain and document the preparation script and explicit panel used for any new experiment.

For the Chicken Heart example, the prepared matrix contains 6,596 spots and 2,771 genes: 747, 1,966, 1,916, and 1,967 spots at days 4, 7, 10, and 14. The separate reference file uses 5, 7, 7, and 6 spatial-domain classes. Numeric timepoint IDs may be `0,1,2,3`, with biological days stored separately; evaluation CSV timepoints must match those input IDs.

## Public source accessions

- Retinal degeneration: [GSE248517](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE248517).
- Chicken Heart development: [GSE149457](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE149457).
- DSS colitis: [GSE245274](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245274).
- Spinal cord injury: [GSE234774](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE234774).

Consult each source's annotation and reuse terms. Some reference regions are computational annotations rather than independent histological ground truth; preserve their source and interpretation when reporting clustering agreement.

## Separate references from training

An evaluation reference has the following columns:

```csv
spot_id,timepoint,reference_region
spot_001,0,region_A
spot_002,0,region_B
```

The evaluator joins by spot ID and checks temporal metadata. Neither `preprocess` nor training uses the reference CSV. Explicit evaluation cluster counts are supplied by the user; they do not change the model's training cluster-center count.
