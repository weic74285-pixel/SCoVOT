import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scovot.evaluation import evaluate_embeddings


def example(tmp_path):
    # Unequal period sizes make spot-weighted averaging detectably incorrect.
    x = np.array([0, 0.1, 10, 10.1, 0, 0.1, 0.2, 0.3, 10, 10.1, 10.2, 10.3])[:, None]
    periods = np.repeat([0, 1], [4, 8])
    ids = [f"s{i:02}" for i in range(12)]
    latent = ad.AnnData(x, obs=pd.DataFrame({"timepoint": periods}, index=ids))
    reference = pd.DataFrame({
        "spot_id": ids, "timepoint": periods,
        "reference_region": ["A", "A", "B", "B", "A", "B", "A", "B", "A", "B", "A", "B"],
    })
    path = tmp_path / "reference.csv"
    reference.to_csv(path, index=False)
    return latent, reference, path


def test_direct_kmeans_equal_period_average_and_predictions(tmp_path):
    latent, _, labels = example(tmp_path)
    metrics, predictions = tmp_path / "metrics.csv", tmp_path / "predictions.csv"
    result = evaluate_embeddings(latent, labels, [2, 2], metrics, predictions)
    assert result.timepoint.tolist() == [0, 1, "AVG"]
    assert result.loc[0, "ARI"] == 1
    for metric in ["ARI", "AMI", "Homogeneity"]:
        assert result.loc[2, metric] == pytest.approx(result.loc[:1, metric].mean())
    weighted_ari = np.average(result.loc[:1, "ARI"], weights=[4, 8])
    assert result.loc[2, "ARI"] != pytest.approx(weighted_ari)
    prediction = pd.read_csv(predictions)
    assert prediction.spot_id.tolist() == latent.obs_names.tolist()
    assert len(pd.read_csv(metrics)) == 3


def test_reference_and_latent_row_order_are_joined_by_identity(tmp_path):
    latent, reference, path = example(tmp_path)
    expected = evaluate_embeddings(latent, path, [2, 2])
    reference.sample(frac=1, random_state=13).to_csv(path, index=False)
    pd.testing.assert_frame_equal(evaluate_embeddings(latent, path, [2, 2]), expected)
    latent = latent[::-1].copy()
    pd.testing.assert_frame_equal(evaluate_embeddings(latent, path, [2, 2]), expected)


@pytest.mark.parametrize("problem", ["duplicate", "missing", "extra", "wrong_period", "missing_label"])
def test_reference_identity_and_metadata_must_match(tmp_path, problem):
    latent, reference, path = example(tmp_path)
    if problem == "duplicate":
        reference.loc[1, "spot_id"] = reference.loc[0, "spot_id"]
    elif problem == "missing":
        reference = reference.iloc[:-1]
    elif problem == "extra":
        reference = pd.concat([reference, pd.DataFrame([{"spot_id": "extra", "timepoint": 0, "reference_region": "A"}])])
    elif problem == "wrong_period":
        reference.loc[0, "timepoint"] = 1
    else:
        reference.loc[0, "reference_region"] = None
    reference.to_csv(path, index=False)
    with pytest.raises(ValueError):
        evaluate_embeddings(latent, path, [2, 2])


def test_cluster_counts_are_explicit_and_not_inferred_from_truth(tmp_path):
    latent, _, path = example(tmp_path)
    with pytest.raises(ValueError, match="exactly one"):
        evaluate_embeddings(latent, path, [2])
    # Using a deliberately different, explicit K is permitted; labels do not set it.
    scores = evaluate_embeddings(latent, path, [1, 1])
    assert scores.n_clusters.iloc[:2].tolist() == [1, 1]


def test_h5ad_input_and_duplicate_latent_spots(tmp_path):
    latent, _, path = example(tmp_path)
    h5ad = tmp_path / "latent.h5ad"
    latent.write_h5ad(h5ad)
    result = evaluate_embeddings(h5ad, path, [2, 2])
    assert result.loc[0, "ARI"] == 1
    latent.obs_names = ["same"] * latent.n_obs
    with pytest.raises(ValueError, match="unique"):
        evaluate_embeddings(latent, path, [2, 2])


@pytest.mark.parametrize("existing", ["metrics", "predictions", "reference"])
def test_evaluation_preserves_old_files_before_writing_any_output(tmp_path, existing):
    latent, _, reference = example(tmp_path)
    metrics, predictions = tmp_path / "scores.csv", tmp_path / "predictions.csv"
    if existing == "reference":
        metrics = reference
    else:
        (metrics if existing == "metrics" else predictions).write_bytes(b"old result")
    old_files = {path: path.read_bytes() for path in [reference, metrics, predictions] if path.exists()}
    with pytest.raises(FileExistsError):
        evaluate_embeddings(latent, reference, [2, 2], metrics, predictions)
    for path, content in old_files.items():
        assert path.read_bytes() == content
    for path in [metrics, predictions]:
        if path not in old_files:
            assert not path.exists()


def test_evaluation_rejects_identical_destinations_before_writing(tmp_path):
    latent, _, reference = example(tmp_path)
    destination = tmp_path / "result.csv"
    with pytest.raises(ValueError, match="different output paths"):
        evaluate_embeddings(latent, reference, [2, 2], destination, destination)
    assert not destination.exists()
