# Release verification

The refactored source was checked on 11 December 2026 using the recorded Linux/Python 3.10.4, PyTorch 2.5.0/CUDA 12.1 environment and an NVIDIA RTX 4090. Existing research environments were used without installing or upgrading packages.

## Numerical compatibility

- Initial parameter names and tensor values matched the frozen benchmark implementation exactly.
- One paired forward pass, backward pass, and AdamW update produced bitwise-equal values.
- The refactored model loaded the original checkpoint state with `strict=True`.
- The native OT backend was rebuilt from unchanged C++ source with GCC 11.4.0. The maximum absolute difference in a paired transport-plan check was `2.78e-17`.

## Training and evaluation

A new 100-epoch Chicken Heart run used seed 1993, two CPU threads, float64, the same 6,596 spots and 2,771 genes, and separate evaluation labels. All losses and the 6,596-by-20 saved embedding were finite. Every per-period metric and its equal-period mean matched the recorded benchmark, with maximum absolute metric difference zero.

| Time point | ARI | AMI | Homogeneity |
| --- | ---: | ---: | ---: |
| Day 4 | 0.425307753356 | 0.518488151293 | 0.532197529686 |
| Day 7 | 0.558977236655 | 0.643555829260 | 0.647338538311 |
| Day 10 | 0.699416074513 | 0.715223118742 | 0.710990725380 |
| Day 14 | 0.727893819302 | 0.676938069780 | 0.668624948693 |
| Equal-period mean | 0.602898720957 | 0.638551292269 | 0.639787935518 |

The maximum absolute difference between the new and recorded embeddings was `1.08e-8`; metric equality does not imply that the entire optimization trajectory was bitwise identical. Full-precision expected metrics are in [the example CSV](../examples/chicken_heart_expected_metrics.csv).

## Software and preservation checks

- All 36 tests passed in the recorded server environment.
- The five-command synthetic workflow completed data generation, preprocessing, 12-epoch GPU training, evaluation, and artifact validation.
- Wheel construction and help/version commands from an isolated wheel installation passed.
- Hashes of 44 protected original source, input, reference, and benchmark-result files remained unchanged.
- Apart from the explicitly selected README model overview, the release contains no manuscript documents, other manuscript figures, real study H5AD files, checkpoints, compiled libraries, or credentials.

The additional input guards report invalid filename prefixes, unsupported timepoint identifiers, and empty inducing-point allocations without changing the valid benchmark computation. Small synthetic slices use at least one spatial neighbor. No dataset-specific model tuning was introduced during this refactoring.

## Dataset notebook update

The expanded regression suite passed all 48 tests in the recorded server environment. The optional graph-degree configuration is tested independently from neighbor sampling; the default Chicken Heart graph and sampling counts remain 6/12/12/12.

Using the current `scovot.models.scovot.SCoVOT` class, three archived SCoVOT checkpoints were loaded with `strict=True` and their embeddings recomputed on GPU: primary retinal SVG, DSS colitis, and spinal cord replicate block 1. All three recomputed embeddings matched their archived embeddings exactly in this check. Retinal and DSS mean ARI/AMI/homogeneity also matched their recorded values exactly. These checks used saved model states and did not retrain these three datasets. The two spinal post-fit 10 × 10 transport plans converged with solver errors below `1e-7`. Hashes of all 11 protected input, reference, checkpoint, and embedding files remained unchanged.

The four dataset notebooks include the outputs of new 100-epoch fits from the public SCoVOT implementation. Each notebook shows the epoch count, a loss summary and spatial domains. The annotated datasets report clustering metrics, and the spinal cord example includes domain composition and post-fit correspondence. The retinal and DSS run manifests confirmed four OpenMP, OpenBLAS, MKL and PyTorch intra-op threads, with one PyTorch inter-op thread.

The new primary retinal SVG and Chicken Heart runs matched the study mean ARI, AMI and homogeneity. The new DSS run returned means of 0.459195, 0.627296 and 0.694809. The DSS notebook displays these scores alongside the reported study values of 0.467202, 0.635356 and 0.703313. The spinal cord notebook includes two 10 × 10 transport plans for adjacent stages.
