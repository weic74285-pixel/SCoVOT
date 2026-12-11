"""Prepared graph degree is explicit and independent of NeighborLoader sampling."""
import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scovot.data import validate_training_data


def _input(sizes):
    total = sum(sizes)
    data = ad.AnnData(
        np.ones((total, 2)),
        obs=pd.DataFrame(
            {"timepoint": np.repeat(np.arange(len(sizes)), sizes)},
            index=[f"s{i}" for i in range(total)],
        ),
    )
    data.layers["counts"] = sparse.csr_matrix(data.X)
    data.obsm["spatial"] = np.column_stack([np.arange(total), np.arange(total) % 7])
    return data


@pytest.mark.parametrize("neighbors", [0, -1, 1.5, "6", True, None, 31, 40])
def test_graph_override_rejected_at_training_boundary(neighbors):
    config = {"max_neighbors": 30, "inducing_point_nums": 40, "z_dim": 20,
              "spatial_graph_neighbors": neighbors}
    with pytest.raises(ValueError, match="spatial_graph_neighbors"):
        validate_training_data(_input([40, 40]), config)


def test_graph_override_accepts_positive_integer():
    config = {"max_neighbors": 30, "inducing_point_nums": 40, "z_dim": 20,
              "spatial_graph_neighbors": 6}
    data = _input([40, 40])
    assert validate_training_data(data, config) is data


@pytest.mark.parametrize("sizes, override, graph_degrees, sample_degrees", [
    ([40, 40], None, [1, 1], [1, 1]),
    ([202, 177, 147, 156], 6, [6, 6, 6, 6], [1, 1, 1, 1]),
    ([747, 1966, 1916, 1967], None, [6, 12, 12, 12], [6, 12, 12, 12]),
])
def test_prepared_graph_override_preserves_sampling(
    monkeypatch, sizes, override, graph_degrees, sample_degrees
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from scovot import training

    data = _input(sizes)
    config = {"max_neighbors": 30, "inducing_point_nums": sum(sizes), "z_dim": 20,
              "knn_cutoff": 6, "batch_size": 512, "dtype": torch.float64,
              "timepoints": np.arange(len(sizes))}
    if override is not None:
        config["spatial_graph_neighbors"] = override
    validate_training_data(data, config)
    graph_calls, sampling_calls = [], []

    def graph(adata, k_cutoff, max_neigh):
        graph_calls.append(k_cutoff)
        # Graph construction is observed without allocating a dense real graph.
        adata.uns["adj"] = np.empty((0, 0))

    def loader(data, **kwargs):
        sampling_calls.append(kwargs["num_neighbors"])
        return object()

    monkeypatch.setattr(training._utils, "_Cal_Spatial_Net", graph)
    monkeypatch.setattr(training, "NeighborLoader", loader)
    training.prepare_dataloader(data, config)
    assert graph_calls == graph_degrees
    assert sampling_calls == [[n, n] for n in sample_degrees]
