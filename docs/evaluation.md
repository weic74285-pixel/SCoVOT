# Evaluation

Evaluation uses the saved latent mean representation directly. It fits a separate KMeans model for each time point and reports adjusted Rand index (ARI), adjusted mutual information (AMI), and homogeneity against the supplied reference regions.

```bash
scovot evaluate -i results/chicken_heart/latent.h5ad --labels data/chicken_labels.csv --clusters 5,7,7,6 -o results/chicken_metrics.csv --predictions results/chicken_predictions.csv
```

## Reference and clustering settings

The CSV must contain `spot_id`, `timepoint`, and `reference_region`. Spot IDs must match the latent file exactly and temporal values must agree. CSV row order does not affect alignment because rows are joined by spot ID.

Provide one cluster count for each time point in chronological order. The evaluator does not infer cluster counts from reference labels. These evaluation counts are independent of `n_clusters`, which controls training cluster-center transport.

KMeans settings are `random_state=1993`, `n_init=10`, `init="k-means++"`, and `algorithm="lloyd"`. Evaluation performs no PCA, UMAP, neighborhood refinement, or spatial-label smoothing. AMI uses scikit-learn's arithmetic normalization.

## Scores and aggregation

The metrics CSV contains one row per time point and an `AVG` row. `AVG` is the unweighted arithmetic mean across included time points, not a pooled-spot score or a spot-count-weighted mean. Optional predictions retain spot order and use local cluster IDs within each time point.

ARI, AMI, and homogeneity quantify agreement with the chosen domain reference. They do not directly measure temporal matching accuracy. Clustering comparisons should use the same spots, reference labels, evaluation cluster counts, aggregation, and evaluation implementation.

## Artifact checks

```bash
python scripts/verify_run.py --run results/chicken_heart --input data/prepared_chicken.h5ad --epochs 100 --metrics results/chicken_metrics.csv --reference-metrics examples/chicken_heart_expected_metrics.csv
```

This command checks saved artifacts and compares supplied scores with the included reference metrics. Matching input gene/spot order and the prepared-input pipeline remains essential. A completed run and finite outputs establish artifact integrity; they do not by themselves establish equality with a historical numerical trajectory.
