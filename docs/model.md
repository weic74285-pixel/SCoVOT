# Model and training flow

SCoVOT combines spatial context and expression representations for domain identification across sampled time points. Each section has its own spots and coordinates; equal spot counts or pointwise spatial registration are not required.

## Spatial and expression branches

The spatial branch uses three mean-GraphSAGE layers. Residual connections and learned global layer weights combine representations at different neighborhood depths. The learned layer weights are shared across spots; they are not a separate attention vector predicted for every spot.

The expression branch uses a sparse variational Gaussian process (SVGP), with spatial coordinates determining kernel relationships. Its encoder and inducing variables provide a posterior mean and variance for the expression representation.

## Variance-conditioned residual fusion

The fusion gate takes the two branch means, their difference, and normalized shifted log variances. It generates a feature-wise residual correction. Both branch means are corrected, and the two corrected means are concatenated to form the latent representation. With the default latent dimension of 20, each branch supplies 10 dimensions.

The decoder samples using this corrected concatenated mean and the original branch variances. The deterministic saved embedding uses corrected means. The gate is learned during training; the mechanism does not establish external calibration of posterior uncertainty.

## Relational temporal transport

At each time point, KMeans produces cluster centers in latent feature space and corresponding spatial cluster centers. FUGW balances differences in cluster-center features with differences in **within-section pairwise spatial relationships**. Spatial coherence controls the geometry weight. Thus, the relational term does not directly compare absolute coordinates across sections.

The transport matrix has one row per source cluster center and one column per target cluster center. With ten centers at each adjacent time point, it is 10 × 10 even when the two sections contain different numbers of spots. Changing the training cluster count changes this matrix size. These centers are aggregate representations, not selected representative spots.

The transport solver computes a nonnegative soft correspondence outside autograd. During an alignment-loss update, that plan is held fixed and the latent representations receive gradients. A plan is therefore neither a directly learned model parameter nor a ground-truth correspondence label.

## Outputs

Training saves latent mean features, the loss history, inducing-point coordinates, and a run manifest. `--save-model` additionally saves the model state. Direct per-time-point KMeans is applied to the saved latent representation for domain evaluation. The temporal plans express section-level correspondence between spatial domains; they do not identify individual cell lineages.

See [reproducibility](reproducibility.md) for the default numerical settings and [evaluation](evaluation.md) for clustering and aggregation.
