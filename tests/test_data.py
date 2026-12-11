import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scovot.data import get_timepoint_order, prepare_data, validate_training_data


CONFIG = {"max_neighbors": 30, "inducing_point_nums": 40, "z_dim": 20}


def training_input():
    counts = np.arange(80 * 3).reshape(80, 3) % 7 + 1
    a = ad.AnnData(
        sparse.csr_matrix(counts.astype(np.float32)),
        obs=pd.DataFrame({"timepoint": np.repeat([0, 1], 40)}, index=[f"s{i}" for i in range(80)]),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    a.layers["counts"] = counts.copy()
    a.obsm["spatial"] = np.column_stack([np.arange(80), np.arange(80) % 5])
    return a


def test_training_boundary_preserves_values_and_aligns_category_codes():
    a = training_input()
    a.obs["timepoint"] = pd.Categorical(a.obs.timepoint, categories=[1, 0, 2], ordered=True)
    x, xy, ids = a.X.toarray(), a.obsm["spatial"].copy(), a.obs_names.copy()
    returned = validate_training_data(a, CONFIG)
    assert returned is a
    assert a.X.dtype == np.float64 and isinstance(a.X, np.ndarray)
    assert sparse.isspmatrix_csr(a.layers["counts"])
    np.testing.assert_array_equal(a.X, x)
    np.testing.assert_array_equal(a.obsm["spatial"], xy)
    assert a.obs_names.equals(ids)
    assert a.obs.timepoint.cat.categories.tolist() == [1, 0]
    np.testing.assert_array_equal(a.obs.timepoint.cat.codes, np.repeat([1, 0], 40))


def test_numeric_timepoints_use_numeric_order_without_reordering_spots():
    a = training_input()[::-1].copy()
    ids = a.obs_names.copy()
    validate_training_data(a, CONFIG)
    assert a.obs.timepoint.cat.categories.tolist() == [0, 1]
    assert a.obs_names.equals(ids)
    assert get_timepoint_order(pd.Series([10, 2, 4])) == [2, 4, 10]
    assert get_timepoint_order(pd.Series(pd.Categorical(["late", "early"], categories=["early", "late"]))) == ["early", "late"]
    with pytest.raises(ValueError, match="chronological"):
        get_timepoint_order(pd.Series(["D10", "D4"]))


def test_training_rejects_float_period_module_keys_without_restricting_evaluation_order():
    a = training_input()
    a.obs["timepoint"] = a.obs.timepoint.astype(float)
    with pytest.raises(ValueError, match="checkpoint module keys"):
        validate_training_data(a, CONFIG)
    assert get_timepoint_order(pd.Series([1.0, 0.5, 0.0])) == [0.0, 0.5, 1.0]


@pytest.mark.parametrize("identifier", ["obs_names", "var_names"])
def test_training_rejects_duplicate_identifiers(identifier):
    a = training_input()
    values = getattr(a, identifier).tolist()
    values[1] = values[0]
    setattr(a, identifier, values)
    with pytest.raises(ValueError, match="unique"):
        validate_training_data(a, CONFIG)


def test_training_rejects_missing_period_and_invalid_spatial():
    a = training_input()
    a.obs.loc[a.obs_names[0], "timepoint"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        validate_training_data(a, CONFIG)
    a = training_input()
    a.obsm["spatial"] = np.zeros((80, 3))
    with pytest.raises(ValueError, match="N-by-2"):
        validate_training_data(a, CONFIG)


@pytest.mark.parametrize("change, message", [
    ({"z_dim": 19}, "even"),
    ({"inducing_point_nums": 81}, "inducing"),
    ({"inducing_point_nums": 1}, "inducing"),
    ({"max_neighbors": 40}, "more spots"),
])
def test_training_config_must_fit_input(change, message):
    with pytest.raises(ValueError, match=message):
        validate_training_data(training_input(), {**CONFIG, **change})


def test_training_rejects_single_period_and_missing_counts():
    a = training_input()
    a.obs["timepoint"] = 0
    with pytest.raises(ValueError, match="two timepoints"):
        validate_training_data(a, CONFIG)
    a = training_input()
    del a.layers["counts"]
    with pytest.raises(ValueError, match="counts"):
        validate_training_data(a, CONFIG)


def test_full_library_normalization_precedes_requested_gene_selection(tmp_path):
    counts = np.array([[1, 3, 6], [4, 2, 14]])
    a = ad.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame({"timepoint": [1, 0], "reference_region": ["not", "features"]}, index=["s1", "s0"]),
        var=pd.DataFrame(index=["a", "b", "c"]),
    )
    a.obsm["spatial"] = np.array([[3.5, 1], [2.5, 4]])
    source, dest, genes = tmp_path / "raw.h5ad", tmp_path / "prepared.h5ad", tmp_path / "genes.txt"
    a.write_h5ad(source)
    genes.write_text("c\na\n", encoding="utf-8")
    result = prepare_data(source, dest, genes_file=genes)
    expected = np.log1p(counts / counts.sum(axis=1, keepdims=True) * 10000)[:, [2, 0]]
    np.testing.assert_allclose(result.X, expected, rtol=0, atol=2e-15)
    np.testing.assert_array_equal(result.layers["counts"].toarray(), counts[:, [2, 0]])
    np.testing.assert_array_equal(result.obsm["spatial"], a.obsm["spatial"])
    assert result.obs_names.tolist() == ["s1", "s0"]
    assert result.obs.timepoint.tolist() == [1, 0]
    assert result.var_names.tolist() == ["c", "a"]
    assert result.X.shape == (2, 2)  # Auxiliary labels never become feature columns.
    assert ad.read_h5ad(dest).var_names.tolist() == ["c", "a"]


def test_prepared_mode_preserves_transformed_values(tmp_path):
    a = training_input()
    original = np.linspace(-2.0, 3.0, 240).reshape(80, 3)
    a.X = original.copy()
    path = tmp_path / "input.h5ad"
    a.write_h5ad(path)
    result = prepare_data(path, tmp_path / "output.h5ad", mode="prepared", target_sum=17)
    np.testing.assert_array_equal(result.X, original)
    np.testing.assert_array_equal(result.layers["counts"].toarray(), a.layers["counts"])


def test_prepared_mode_requires_original_counts(tmp_path):
    a = training_input()
    del a.layers["counts"]
    path = tmp_path / "input.h5ad"
    a.write_h5ad(path)
    with pytest.raises(ValueError, match="prepared mode requires"):
        prepare_data(path, tmp_path / "output.h5ad", mode="prepared")


def test_preparation_preserves_existing_output_and_source_bytes(tmp_path):
    source, destination = tmp_path / "source.h5ad", tmp_path / "existing.h5ad"
    training_input().write_h5ad(source)
    original_source = source.read_bytes()
    destination.write_bytes(b"existing result must survive")
    with pytest.raises(FileExistsError):
        prepare_data(source, destination)
    assert destination.read_bytes() == b"existing result must survive"
    assert source.read_bytes() == original_source
    with pytest.raises(FileExistsError):
        prepare_data(source, source)
    assert source.read_bytes() == original_source


@pytest.mark.parametrize("gene_list", ["g1\ng1", "absent", ""])
def test_gene_list_rejects_duplicates_missing_or_empty_lists(tmp_path, gene_list):
    a = training_input()
    path, genes = tmp_path / "input.h5ad", tmp_path / "genes.txt"
    a.write_h5ad(path)
    genes.write_text(gene_list, encoding="utf-8")
    with pytest.raises(ValueError):
        prepare_data(path, tmp_path / "output.h5ad", genes_file=genes)


def test_toy_writer_preserves_existing_reference_before_creating_data(tmp_path):
    import runpy
    from pathlib import Path

    make_toy = runpy.run_path(str(Path(__file__).parents[1] / "examples/make_toy_data.py"))["make_toy_data"]
    data, reference = tmp_path / "toy.h5ad", tmp_path / "reference.csv"
    reference.write_bytes(b"existing labels")
    with pytest.raises(FileExistsError):
        make_toy(data, reference)
    assert reference.read_bytes() == b"existing labels"
    assert not data.exists()
