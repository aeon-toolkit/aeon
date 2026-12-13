"""Result loading tests."""

import os

import numpy as np
import pandas as pd
import pytest
from pytest import raises

import aeon
from aeon.benchmarking.results_loaders import (
    CONNECTION_ERRORS,
    NAME_ALIASES,
    VALID_RESULT_MEASURES,
    estimator_alias,
    get_available_estimators,
    get_estimator_results,
    get_estimator_results_as_array,
    write_estimator_results,
)
from aeon.testing.testing_config import PR_TESTING
from aeon.testing.utils.deep_equals import deep_equals


def test_name_alias_unique():
    """Test the estimator name aliasing."""
    for key, value in NAME_ALIASES.items():
        assert isinstance(value, list)
        assert len(value) == len(set(value))
        assert all(key.lower() != v.lower() for v in value)


def test_estimator_alias():
    """Test the estimator name aliasing."""
    name = estimator_alias("hivecotev2")
    name2 = estimator_alias("hc2")
    assert name == "HC2" and name2 == "HC2"

    name = estimator_alias("FP")
    name2 = estimator_alias("FreshPRINCEClassifier")
    assert name == "FreshPRINCE" and name2 == "FreshPRINCE"

    name = estimator_alias("WEASEL-Dilation")
    name2 = estimator_alias("WEASEL")
    assert name == "WEASEL-2.0" and name2 == "WEASEL-1.0"

    with raises(ValueError, match="Unknown estimator name"):
        estimator_alias("NotAnEstimator")


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because it relies on external website.",
)
@pytest.mark.xfail(raises=CONNECTION_ERRORS)
def test_get_available_estimators():
    """Test the get_available_estimators function for tsc.com results."""
    # classifiers dataframe
    classifiers = get_available_estimators(task="classification")
    assert isinstance(classifiers, pd.DataFrame)
    assert classifiers.isin(["HC2"]).any().any()

    # regressors list
    regressors = get_available_estimators(task="regression", as_list=True)
    assert isinstance(regressors, list)
    assert "DrCIF" in regressors

    # invalid
    with pytest.raises(
        ValueError, match="not available on timeseriesclassification.com"
    ):
        get_available_estimators(task="smiling")


cls = ["HIVECOTEV2", "FreshPRINCE", "InceptionTime"]
data = ["Chinatown", "ItalyPowerDemand", "Tools"]
data_path = os.path.join(
    os.path.dirname(aeon.__file__),
    "testing/example_results_files/",
)


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because of intermittent fail for read/write",
)
@pytest.mark.xfail(raises=CONNECTION_ERRORS)
@pytest.mark.parametrize(
    "path", [data_path, "https://timeseriesclassification.com/results/ReferenceResults"]
)
def test_get_estimator_results(path):
    """Test loading results returned in a dict."""
    res = get_estimator_results(cls, datasets=data, path=path)
    assert isinstance(res, dict)
    assert len(res) == 3
    assert all(len(v) == 2 for v in res.values())
    assert res["HIVECOTEV2"]["Chinatown"] == 0.9825072886297376

    # test resamples
    res2 = get_estimator_results(cls, datasets=data, num_resamples=30, path=path)
    assert isinstance(res2, dict)
    assert len(res2) == 3
    assert all(len(v) == 2 for v in res2.values())
    assert isinstance(res2["HIVECOTEV2"]["Chinatown"], np.ndarray)
    assert res2["HIVECOTEV2"]["Chinatown"].flags.writeable
    assert len(res2["HIVECOTEV2"]["Chinatown"]) == 30
    assert res2["HIVECOTEV2"]["Chinatown"][0] == 0.9825072886297376
    np.testing.assert_almost_equal(
        np.average(res2["HIVECOTEV2"]["ItalyPowerDemand"]), 0.9630385487528343
    )

    res3 = get_estimator_results(cls, datasets=data, num_resamples=None, path=path)
    assert deep_equals(res3, res2)

    with pytest.raises(ValueError, match="not a valid task"):
        get_estimator_results(cls, datasets=data, task="invalid")
    with pytest.raises(ValueError, match="not a valid type"):
        get_estimator_results(cls, datasets=data, measure="invalid")


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because of intermittent fail for read/write",
)
@pytest.mark.xfail(raises=CONNECTION_ERRORS)
@pytest.mark.parametrize(
    "path", [data_path, "https://timeseriesclassification.com/results/ReferenceResults"]
)
def test_get_estimator_results_as_array(path):
    """Test loading results returned in an array."""
    res, names = get_estimator_results_as_array(
        cls,
        datasets=data,
        path=path,
    )
    assert isinstance(res, np.ndarray)
    assert res.shape == (2, 3)
    assert res[0][0] == 0.9825072886297376
    assert isinstance(names, list)
    assert len(names) == 2
    assert names == ["Chinatown", "ItalyPowerDemand"]

    res2, names2 = get_estimator_results_as_array(
        cls,
        datasets=data,
        path=path,
        include_missing=True,
    )
    assert isinstance(res2, np.ndarray)
    assert res2.shape == (3, 3)
    assert res2[0][0] == 0.9825072886297376
    assert np.isnan(res2[2][2])
    assert len(names2) == 3
    assert names2 == data

    # test resamples
    res3, names3 = get_estimator_results_as_array(
        cls,
        datasets=data,
        num_resamples=10,
        path=path,
        include_missing=True,
    )
    assert isinstance(res3, np.ndarray)
    assert res3.shape == (3, 3)
    assert res3[1][1] == 0.9524781341107872
    assert np.isnan(res3[2][0])
    assert names3 == names2

    res4, names4 = get_estimator_results_as_array(
        cls, datasets=data, num_resamples=None, path=path, include_missing=True
    )
    assert isinstance(res4, np.ndarray)
    assert res4.shape == (3, 3)
    np.testing.assert_almost_equal(res4[1][0], 0.9630385487528343)

    # all datasets
    res5, names5 = get_estimator_results_as_array(
        "HIVECOTEV2", datasets=None, path=path
    )
    assert isinstance(res5, np.ndarray)
    assert res5.shape == (112, 1)
    assert isinstance(names5, list)
    assert len(names5) == 112


@pytest.mark.skipif(
    PR_TESTING,
    reason="Only run on overnights because of intermittent fail for read/write",
)
@pytest.mark.xfail(raises=CONNECTION_ERRORS)
@pytest.mark.parametrize("task", ["classification", "regression", "clustering"])
def test_load_all_estimator_results(task):
    """Run through estimators from get_available_estimators and load results."""
    estimators = get_available_estimators(task=task, as_list=True)
    for measure in VALID_RESULT_MEASURES[task]:
        for est in estimators:
            res, names = get_estimator_results_as_array(
                est,
                task=task,
                measure=measure,
            )
            assert res.shape[0] > 25
            assert res.shape[1] == 1


def test_write_estimator_results_round_trip(tmp_path):
    """Write single- and multi-resample results and read them back unchanged."""
    single = {
        "HIVECOTEV2": {"Chinatown": 0.9825, "Adiac": 0.8107},
        "FreshPRINCE": {"Chinatown": 0.9710, "Adiac": 0.8414},
    }
    written = write_estimator_results(single, path=tmp_path)
    assert len(written) == 2
    assert (tmp_path / "classification" / "accuracy" / "HC2_accuracy.csv").exists()
    assert (
        tmp_path / "classification" / "accuracy" / "FreshPRINCE_accuracy.csv"
    ).exists()

    loaded = get_estimator_results(
        estimators=["HIVECOTEV2", "FreshPRINCE"],
        datasets=["Chinatown", "Adiac"],
        num_resamples=1,
        path=str(tmp_path),
    )
    assert loaded.keys() == single.keys()
    for est, scores in single.items():
        assert loaded[est].keys() == scores.keys()
        for dataset, expected in scores.items():
            assert loaded[est][dataset] == pytest.approx(expected)

    multi = {
        "HC2": {
            "Chinatown": np.array([0.98, 0.97, 0.99]),
            "Adiac": np.array([0.81, 0.80, 0.82]),
        }
    }
    write_estimator_results(
        multi, path=tmp_path, task="classification", measure="balacc"
    )
    loaded_multi = get_estimator_results(
        estimators=["HC2"],
        datasets=["Chinatown", "Adiac"],
        num_resamples=None,
        task="classification",
        measure="balacc",
        path=str(tmp_path),
    )
    assert deep_equals(loaded_multi, multi)

    arr, names = get_estimator_results_as_array(
        estimators=["HC2"],
        datasets=["Chinatown", "Adiac"],
        num_resamples=None,
        task="classification",
        measure="balacc",
        path=str(tmp_path),
    )
    assert names == ["Chinatown", "Adiac"]
    np.testing.assert_allclose(arr.ravel(), [0.98, 0.81])


def test_write_estimator_results_custom_name_and_validation(tmp_path):
    """Test custom estimator names without aliasing and invalid argument errors."""
    results = {"CustomEstimator": {"DatasetA": [1.0, 2.0]}}
    written = write_estimator_results(
        results,
        path=tmp_path,
        task="regression",
        measure="mse",
        use_estimator_alias=False,
    )
    assert written == [tmp_path / "regression" / "mse" / "CustomEstimator_mse.csv"]

    with pytest.raises(ValueError, match="not a valid task"):
        write_estimator_results(results, path=tmp_path, task="invalid")
    with pytest.raises(ValueError, match="not a valid type"):
        write_estimator_results(results, path=tmp_path, measure="invalid")
    with pytest.raises(ValueError, match="scalar or 1D sequence"):
        write_estimator_results(
            {"CustomEstimator": {"DatasetA": np.zeros((2, 2))}},
            path=tmp_path,
            use_estimator_alias=False,
        )
