# Input and evaluation contract

SCoVOT trains on an AnnData H5AD with:

- Unique `obs_names` (spot identifiers) and `var_names` (gene identifiers).
- `obs['timepoint']` containing numeric period IDs, or a pandas categorical whose categories explicitly give chronological order. Numeric IDs are ordered numerically. Existing categorical order is retained and unused categories are removed. Plain string names are not automatically sorted or parsed.
- `obsm['spatial']` containing finite original coordinates with shape `(N, 2)`.
- `X` containing expression features and `layers['counts']` containing nonnegative integer-valued raw counts for the same selected genes.

`validate_training_data(adata, config)` validates the training boundary and returns the same object. It converts `X` to a **dense float64 array** and the count layer to CSR, preserving feature values and spot/gene/coordinate order. Sparse inputs therefore need memory for `8 * N * G` bytes of dense expression, plus the original arrays and model allocations. Standardized prepared expression may contain negative values; the raw count layer may not.

The trainer reads `adata.obs['timepoint'].cat.categories.to_numpy()` as its period order. This must also define the model's period-specific branches: sorting a second independent period list can misalign one-hot codes and model branches. Numeric Chicken Heart IDs `0, 1, 2, 3` retain that order.

For training, each period's string representation becomes a checkpoint module key and must be nonempty and contain no `.`. Use integer period IDs (not floating-point values such as `0.0`) or categorical names meeting this constraint; retain biological times such as `0.5` days in a separate `obs` column. The independent evaluator can still order numeric floating-point timepoints.

Training requires at least two periods, more spots per period than `max_neighbors` (30 by default), a positive even `z_dim`, and `timepoint_count <= inducing_point_nums <= N`. The trainer must check that its pooled random inducing-point draw includes each period; a valid total count alone does not guarantee coverage.

Observation metadata are never appended to expression features. Reference region labels belong in the external evaluation CSV; preparation does not use them to choose genes, features or clusters. Auxiliary metadata may remain in `obs`, but the model uses only its documented timepoint/batch fields.

## Preparation

```python
from scovot.data import prepare_data

prepare_data('raw.h5ad', 'prepared.h5ad', genes_file='genes.txt', mode='lognorm')
```

`lognorm` uses raw `layers['counts']` when present, otherwise raw `X`. It normalizes **the complete input library** per spot to `target_sum=10000`, applies `log1p`, then selects the requested genes. The original selected-gene counts are saved as CSR in `layers['counts']`. All-zero libraries cannot be normalized.

The optional UTF-8 gene file contains one exact `var_names` identifier per nonblank line. Requested order is preserved; duplicate or absent genes are errors. No gene file means all genes. No HVG or SVG selection is performed automatically.

`mode='prepared'` copies supplied `X` values without normalization, log transformation or scaling, and requires the original raw count layer. It supports externally prepared SVG/HVG pipelines. The generic `lognorm` mode is not a claim to reproduce the manuscript's distinct preprocessing pipelines: exact gene lists, normalization and scaling must be supplied for the intended experiment.

Preparation preserves spot order, timepoint values and coordinates. Dense float64 selected-gene expression is written to the output H5AD; training-specific graph-size checks run when the trainer validates it. Preparation refuses to overwrite an existing output, including the input file.

## Evaluation

```python
from scovot.evaluation import evaluate_embeddings

scores = evaluate_embeddings(
    'latent.h5ad', 'reference.csv', clusters=[5, 7, 7, 6],
    output_csv='metrics.csv', predictions_csv='predictions.csv',
)
```

The reference CSV requires `spot_id,timepoint,reference_region`. Its spot IDs must be unique and match latent spot IDs exactly. Rows are joined by spot ID; each joined timepoint must agree with latent metadata. Missing, extra or duplicated spots and missing reference values are errors. CSV ordering does not alter scores.

Cluster counts are always explicit, in ascending numeric period order (declared categorical order for named periods); the evaluator never infers K from truth. Each period uses its saved latent features directly with KMeans: `random_state=1993`, `n_init=10`, `init='k-means++'`, `algorithm='lloyd'`. No UMAP or PCA is fitted for evaluation. Reported scores are ARI, AMI and homogeneity. The `AVG` row gives each included period equal weight, independent of spot counts. Optional predictions retain the latent spot order and use local per-period cluster IDs. Both output paths are checked before writing: neither may exist, and metrics and predictions must use different paths.

## Synthetic example

`python examples/make_toy_data.py --output toy_raw.h5ad --reference toy_reference.csv` creates two synthetic periods with 48 spots each, spatial structure and positive integer counts using seed 1993. The reference file is separate from training features. These synthetic data are for checking the workflow and are not paper data or a biological benchmark.

## Dataset notebook configurations

The four dataset notebooks each call the SCoVOT package. `configs/retina_svg.yaml` uses 682 pooled inducing points and sets `spatial_graph_neighbors: 6` to retain the primary-retina study graph. This optional setting controls graph construction only; NeighborLoader sampling keeps its separate formula (one neighbor per hop for these small retinal sections). Other dataset configurations retain the default graph formula. The optional value must be a positive integer no larger than `max_neighbors` and smaller than every section's spot count.

The retinal and DSS source references use `reference_label`; the notebooks rename it to `reference_region` in a new evaluation file. When the source reference omits `timepoint`, the notebook joins it from the input observation metadata by `spot_id`. It never derives training features or cluster counts from reference annotations. The spinal cord example has no regional reference CSV and reports domains and correspondence instead.
