# Reproducibility settings

The default configuration follows the recorded Chicken Heart training setup. It trains from scratch for 100 epochs with seed 1993, float64 model arithmetic, and ten training cluster centers per time point. The prepared study input is required; the synthetic example is only a workflow check.

## Runtime

The recorded run uses the following settings. The training entry point sets the thread variables and configures PyTorch before loading the training implementation:

| Setting | Value |
| --- | --- |
| Random seed / `PYTHONHASHSEED` | 1993 by default |
| `OMP_NUM_THREADS` | 2 by default |
| `OPENBLAS_NUM_THREADS` | 2 by default |
| `MKL_NUM_THREADS` | Unset in the recorded run; leave unset |
| PyTorch intra-op threads | 2 by default |
| PyTorch inter-op threads | Original runtime default, not forced |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` |
| Deterministic algorithms | Enabled |
| TF32 | Disabled |
| Model dtype | float64 |

`--threads` controls the first two thread environment variables and PyTorch intra-op threads. Existing `CUBLAS_WORKSPACE_CONFIG` and `PYTHONHASHSEED` values are preserved; for reproduction, launch Python with `PYTHONHASHSEED=1993` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and leave `MKL_NUM_THREADS` unset. Setting `PYTHONHASHSEED` after Python starts does not change that process's hash initialization. The recorded host's inter-op default was 64; this is a recorded observation, not a portable requirement. Changing the computational environment can change rounding, KMeans initialization decisions, and subsequent optimization even with the same seed.

For the recorded Linux launch settings:

```bash
env -u MKL_NUM_THREADS PYTHONHASHSEED=1993 CUBLAS_WORKSPACE_CONFIG=:4096:8 scovot train --config configs/chicken_heart.yaml -i data/prepared_chicken.h5ad -o results/chicken_heart --device cuda:0 --threads 2 --save-model
```

## Configuration and outputs

The packaged `scovot/config.yaml` and `configs/chicken_heart.yaml` use the default study settings. Training and evaluation cluster counts are separate: `n_clusters: 10` controls training transport, whereas `--clusters 5,7,7,6` controls Chicken Heart evaluation.

The output directory contains:

- `latent.h5ad`: corrected latent means and spot metadata.
- `loss.csv`: per-epoch loss history.
- `inducing_points.csv`: sampled inducing coordinates and timepoints.
- `run_manifest.json`: input hash, configuration, software/runtime settings, and saved-artifact hashes.
- `scovot_model.pth`: model state, when `--save-model` is supplied.

Use a new output directory for each run. Preprocessing and evaluation similarly require new output files. The native backend is compiled from the included source; the build prints its compiler and flags. Compiler and runtime differences may affect last-bit values.

## What to retain with a result

Retain the prepared-input checksum, exact gene list and order, observation order, source annotation provenance, configuration, installation versions, compiler information, command line, run manifest, and evaluation CSV. Compare per-time-point scores as well as the equal-time-point mean. The release uses one specified seed; it does not provide a multi-seed uncertainty estimate.

The default code performs the recorded native transport computation. It does not silently insert an alternative numerical solver or substitute a result from another run. The manuscript's separately identified solver-stabilization analyses are not a change to this default training interface.
