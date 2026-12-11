"""Cluster-center FUGW using latent features and relative spatial geometry."""
import numpy as np
import ot
from scipy.spatial.distance import cdist
from .ot_solvers import compute_transport_map


def relative_cost(cost):
    positive = cost[cost > 0]
    return cost / max(float(np.median(positive)), 1e-12) if len(positive) else cost


def cluster_spatial_geometry(coordinates, assignments, n_clusters):
    coordinates = np.asarray(coordinates, dtype=np.float64)
    assignments = np.asarray(assignments, dtype=np.int64)
    centers = []
    empty = False
    for index in range(n_clusters):
        members = coordinates[assignments == index]
        empty = empty or len(members) == 0
        centers.append(members.mean(0) if len(members) else coordinates.mean(0))
    centers = np.stack(centers)
    within = np.square(coordinates - centers[assignments]).sum()
    total = np.square(coordinates - coordinates.mean(0)).sum()
    coherence = float(np.clip(1 - within / total, 0, 1)) if total > 0 and not empty else 0.
    return relative_cost(cdist(centers, centers)), coherence


def relational_transport(source, target, source_geometry, target_geometry,
                         source_coherence, target_coherence, config, use_geometry):
    feature_cost = relative_cost(cdist(source, target, 'sqeuclidean'))
    # Preserve the archived feature-only unbalanced-OT initialization.
    initial = compute_transport_map(source, target, dict(config))
    if not np.isfinite(initial).all() or initial.sum() <= 0:
        raise ValueError('Invalid initialization for relational transport')
    initial = initial / initial.sum()
    weight = np.sqrt(source_coherence * target_coherence) if use_geometry else 0.
    scale = np.sqrt(weight)
    plan, _, log = ot.gromov.fused_unbalanced_gromov_wasserstein(
        source_geometry * scale, target_geometry * scale,
        wx=ot.unif(len(source)), wy=ot.unif(len(target)),
        reg_marginals=(config['lambda1'], config['lambda2']), epsilon=config['epsilon'],
        alpha=1., M=feature_cost, init_pi=initial, unbalanced_solver='sinkhorn',
        max_iter=100, tol=1e-7, max_iter_ot=500, tol_ot=1e-7, log=True)
    error = float(log['error'][-1]) if len(log['error']) else 0.
    if not np.isfinite(plan).all() or np.any(plan < 0) or plan.sum() <= 0:
        raise ValueError('Relational transport produced an invalid plan')
    if not np.isfinite(error) or error > 1e-6:
        raise RuntimeError(f'Relational transport did not converge: {error}')
    return plan, {'geometry_weight': float(weight), 'solver_error': error,
                  'iterations': len(log['error']), 'total_mass': float(plan.sum())}
