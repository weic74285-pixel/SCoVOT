"""Keep random sampling unchanged and explain an empty timepoint allocation."""
import numpy as np
import pandas as pd
import anndata
import pytest


def test_empty_timepoint_inducing_sample_fails_before_graph_construction(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from scovot import training

    data = anndata.AnnData(np.ones((80, 2)),
                          obs=pd.DataFrame({"timepoint": np.repeat([0, 1], 40)},
                                           index=[f"s{i}" for i in range(80)]))
    data.obsm["spatial"] = np.column_stack([np.arange(80), np.arange(80) % 7])
    calls = []
    def sample(population, k):
        calls.append(k)
        return [0, 1]
    monkeypatch.setattr(training.random, "sample", sample)
    with pytest.raises(ValueError, match="inducing"):
        training.prepare_dataloader(data, {"timepoints": np.array([0, 1]), "inducing_point_nums": 2})
    assert calls == [2], "The original sample must not be silently retried"
