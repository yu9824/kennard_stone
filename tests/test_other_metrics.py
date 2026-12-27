import numpy as np
import pytest
import scipy.spatial.distance
from numpy.testing import assert_array_equal

from kennard_stone import KFold, train_test_split

# Metrics removed from SciPy (and hence from scikit-learn's valid metrics).
# 'sokalmichener': deprecated in SciPy 1.15, removed in SciPy 1.17.
METRICS_REMOVED_FROM_SCIPY = ("sokalmichener",)


def test_train_test_split(prepare_data):
    X, y = prepare_data

    METRICS = (
        "cityblock",
        "cosine",
        "euclidean",
        "l1",
        "l2",
        "manhattan",
        "braycurtis",
        "canberra",
        "chebyshev",
        "correlation",
        "dice",
        "hamming",
        "jaccard",
        "mahalanobis",
        "minkowski",
        "rogerstanimoto",
        "russellrao",
        "seuclidean",
        "sokalmichener",
        "sokalsneath",
        "sqeuclidean",
        "yule",
    )

    for metric in METRICS:
        if metric in METRICS_REMOVED_FROM_SCIPY and not hasattr(
            scipy.spatial.distance, metric
        ):
            continue
        train_test_split(X, y, test_size=0.2, metric=metric, n_jobs=-1)


def _single_feature_data(constant_columns):
    X = np.array([0.0, 1.0, 4.0, 10.0, 22.0, 46.0, 95.0, 195.0, 396.0])[
        :, None
    ]
    if constant_columns:
        X = np.column_stack((np.zeros(len(X)), X, np.ones(len(X))))
    return X


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("constant_columns", [True, False])
@pytest.mark.parametrize("init", ["farthest_from_mean", "farthest_pair"])
def test_single_feature_mahalanobis_split(scale, constant_columns, init):
    X = _single_feature_data(constant_columns)
    y = np.arange(len(X))

    actual = train_test_split(
        X, y, test_size=3, metric="mahalanobis", scale=scale, init=init
    )
    expected = train_test_split(
        X, y, test_size=3, metric="euclidean", scale=scale, init=init
    )

    # In one dimension these distances differ by a positive scale factor.
    for actual_array, expected_array in zip(actual, expected, strict=True):
        assert_array_equal(actual_array, expected_array)


@pytest.mark.parametrize("scale", [True, False])
@pytest.mark.parametrize("constant_columns", [True, False])
def test_single_feature_mahalanobis_kfold(scale, constant_columns):
    X = _single_feature_data(constant_columns)

    actual = KFold(n_splits=3, metric="mahalanobis", scale=scale).split(X)
    expected = KFold(n_splits=3, metric="euclidean", scale=scale).split(X)

    for (train, test), (expected_train, expected_test) in zip(
        actual, expected, strict=True
    ):
        assert_array_equal(train, expected_train)
        assert_array_equal(test, expected_test)
