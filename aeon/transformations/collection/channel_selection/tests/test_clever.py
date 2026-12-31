"""Tests for the CLeVer family of channel selectors."""

import numpy as np
import pytest

from aeon.transformations.collection.channel_selection import (
    CLeVerCluster,
    CLeVerHybrid,
    CLeVerRank,
)

CLEVER_CLASSES = [CLeVerRank, CLeVerCluster, CLeVerHybrid]


def _make_clever_data(seed=0, n_cases=12, n_timepoints=30):
    """Create correlated channels with a nondegenerate eigenspectrum."""
    rng = np.random.default_rng(seed)
    X = np.empty((n_cases, 6, n_timepoints))
    for case in range(n_cases):
        first = rng.normal(size=n_timepoints)
        second = rng.normal(size=n_timepoints)
        third = rng.normal(size=n_timepoints)
        X[case, 0] = first + 0.02 * rng.normal(size=n_timepoints)
        X[case, 1] = first + 0.25 * rng.normal(size=n_timepoints)
        X[case, 2] = 0.65 * first + 0.35 * second
        X[case, 3] = second + 0.03 * rng.normal(size=n_timepoints)
        X[case, 4] = second + 0.4 * rng.normal(size=n_timepoints)
        X[case, 5] = third + 0.1 * first
    return X


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_unsupervised_selection(estimator_class):
    """Changing labels leaves the selected channels and their input order intact."""
    X = _make_clever_data()
    n_channels = 3
    kwargs = {"n_channels": n_channels}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 7
    first = estimator_class(**kwargs)
    second = estimator_class(**kwargs)

    first.fit(X, np.arange(len(X)) % 2)
    second.fit(X, np.arange(len(X)) % 3)

    assert first.channels_selected_ == second.channels_selected_
    assert len(first.channels_selected_) == n_channels
    assert first.channels_selected_ == sorted(set(first.channels_selected_))
    np.testing.assert_array_equal(first.transform(X), X[:, first.channels_selected_])
    np.testing.assert_allclose(first.common_matrix_, second.common_matrix_)
    np.testing.assert_allclose(
        first.dcpc_.T @ first.dcpc_, second.dcpc_.T @ second.dcpc_
    )
    if estimator_class is not CLeVerRank:
        np.testing.assert_array_equal(first.cluster_labels_, second.cluster_labels_)


def test_clever_controlled_dcpc_projection_and_orientation():
    """Check the shared DCPC stage against an independently derived subspace."""
    signal = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    X = np.array(
        [
            [signal, signal, -signal],
            [3 * signal, 0.5 * signal, -2 * signal],
        ]
    )
    selector = CLeVerRank(n_channels=1, variance_threshold=0.8).fit(X)

    direction = np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)
    expected_projection = np.outer(direction, direction)
    np.testing.assert_array_equal(selector.case_n_components_, [1, 1])
    assert selector.n_components_ == 1
    assert selector.dcpc_.shape == (1, 3)
    np.testing.assert_allclose(
        selector.dcpc_.T @ selector.dcpc_, expected_projection, atol=1e-12
    )
    np.testing.assert_allclose(
        selector.common_matrix_, 2 * expected_projection, atol=1e-12
    )


def test_clever_uses_maximum_case_component_count():
    """Use the maximum case count for projections up to each case's rank."""
    first = np.array([1.0, 1.0, -1.0, -1.0])
    second = np.array([1.0, -1.0, 1.0, -1.0])
    third = np.array([1.0, -1.0, -1.0, 1.0])
    X = np.array(
        [
            [first, first, first],
            [first, first + 0.1 * second, first + 0.1 * third],
            [first, second, third],
        ]
    )
    selector = CLeVerRank(n_channels=1, variance_threshold=0.8).fit(X)

    np.testing.assert_array_equal(selector.case_n_components_, [1, 1, 3])
    assert selector.n_components_ == X.shape[1]
    # Only the first case has rank one. The other two span the full space.
    n_channels = X.shape[1]
    expected = np.ones((n_channels, n_channels)) / n_channels + 2 * np.eye(n_channels)
    np.testing.assert_allclose(selector.common_matrix_, expected, atol=1e-12)
    np.testing.assert_allclose(selector.channel_scores_, 1.0)
    assert selector.channels_selected_ == [0]


def test_clever_rank_deficient_cases_ignore_constant_channel():
    """Null directions in rank-one cases must not promote a constant channel."""
    s = np.array([1.0, -1.0, 1.0, -1.0])
    t = np.array([1.0, 1.0, -1.0, -1.0])
    z = np.zeros_like(s)
    X = np.array([[z, s, s]] * 3 + [[z, s, t]])
    selector = CLeVerRank(n_channels=1).fit(X)
    np.testing.assert_allclose(selector.common_matrix_[0], 0.0, atol=1e-12)
    assert selector.channels_selected_ == [1]


def test_clever_cluster_and_hybrid_share_clustering():
    """The same clusters yield distinct nearest and highest-scoring members."""
    X = _make_clever_data(seed=1)
    kwargs = {"n_channels": 3, "random_state": 19}
    cluster = CLeVerCluster(**kwargs).fit(X)
    hybrid = CLeVerHybrid(**kwargs).fit(X)

    np.testing.assert_array_equal(cluster.cluster_labels_, hybrid.cluster_labels_)
    np.testing.assert_allclose(cluster.cluster_centers_, hybrid.cluster_centers_)
    assert cluster.inertia_ == pytest.approx(hybrid.inertia_)
    # Channels 3 and 4 are equidistant from their midpoint. For channels
    # 0, 1 and 2 the nearest member differs from the highest scoring one.
    assert cluster.channels_selected_ == [0, 3, 5]
    assert hybrid.channels_selected_ == [2, 3, 5]


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_fixed_seed_repeated_fits(estimator_class):
    """Repeated fits are deterministic when the random state is fixed."""
    X = _make_clever_data()
    kwargs = {"n_channels": 3}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 11
    selector = estimator_class(**kwargs)
    selector.fit(X)
    first_selected = selector.channels_selected_.copy()
    first_projection = selector.dcpc_.T @ selector.dcpc_
    first_labels = getattr(selector, "cluster_labels_", None)
    if first_labels is not None:
        first_labels = first_labels.copy()

    selector.fit(X)

    assert selector.channels_selected_ == first_selected
    np.testing.assert_allclose(selector.dcpc_.T @ selector.dcpc_, first_projection)
    if first_labels is not None:
        np.testing.assert_array_equal(selector.cluster_labels_, first_labels)


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_case_order_invariance(estimator_class):
    """Reordering cases preserves the common subspace and selected channels."""
    X = _make_clever_data()
    kwargs = {"n_channels": 3}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 5
    first = estimator_class(**kwargs).fit(X)
    second = estimator_class(**kwargs).fit(X[::-1])

    np.testing.assert_allclose(first.common_matrix_, second.common_matrix_, atol=1e-12)
    np.testing.assert_allclose(
        first.dcpc_.T @ first.dcpc_,
        second.dcpc_.T @ second.dcpc_,
        atol=1e-12,
    )
    assert first.channels_selected_ == second.channels_selected_


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_constant_channel_in_one_case(estimator_class):
    """A channel constant in one case remains usable through the other cases."""
    X = _make_clever_data()
    channel = 2
    X[0, channel] = 4.0
    kwargs = {"n_channels": 2}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 0
    selector = estimator_class(**kwargs).fit(X)
    assert selector.common_matrix_[channel, channel] > 0


def test_clever_constant_channel_has_zero_score():
    """A repeated decimal has zero loading even if its mean rounds differently."""
    X = _make_clever_data(n_timepoints=100)
    X[:, 0] = 98.6
    selector = CLeVerRank(n_channels=1).fit(X)
    assert selector.channel_scores_[0] == pytest.approx(0.0, abs=1e-12)
    assert 0 not in selector.channels_selected_


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_channel_scale_invariance(estimator_class):
    """Changing units across channels preserves the projection and selection."""
    X = _make_clever_data()
    kwargs = {"n_channels": 3}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 5
    reference = estimator_class(**kwargs).fit(X)
    scales = np.resize([1e-20, 1.0, 1e200], X.shape[1])
    # The base class variance check squares the original observations.
    with np.errstate(over="ignore"):
        scaled = estimator_class(**kwargs).fit(X * scales[:, None])
    np.testing.assert_allclose(
        scaled.common_matrix_, reference.common_matrix_, atol=1e-12
    )
    assert scaled.channels_selected_ == reference.channels_selected_


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_all_channels_constant_in_case(estimator_class):
    """An entirely constant case has no explained variance and raises clearly."""
    X = _make_clever_data(n_timepoints=100)
    X[3] = 98.6
    kwargs = {"n_channels": 2}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 0
    with pytest.raises(ValueError, match="All channels in case"):
        estimator_class(**kwargs).fit(X)


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_one_channel_and_select_all(estimator_class):
    """One-channel inputs and K equal to all channels satisfy the selector contract."""
    rng = np.random.default_rng(0)
    X_one = rng.normal(size=(5, 1, 10))
    kwargs = {"n_channels": 1}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 0
    one = estimator_class(**kwargs).fit(X_one)
    assert one.channels_selected_ == [0]
    assert one.transform(X_one).shape == X_one.shape

    X = _make_clever_data(n_cases=8)
    kwargs["n_channels"] = X.shape[1]
    all_channels = estimator_class(**kwargs).fit(X)
    assert all_channels.channels_selected_ == list(range(X.shape[1]))


@pytest.mark.parametrize("estimator_class", CLEVER_CLASSES)
def test_clever_two_timepoints(estimator_class):
    """Very short nonconstant series remain valid correlation inputs."""
    X = np.array(
        [
            [[0.0, 1.0], [1.0, 0.0]],
            [[2.0, 4.0], [-1.0, 1.0]],
            [[-2.0, 3.0], [4.0, -3.0]],
        ]
    )
    kwargs = {"n_channels": 1}
    if estimator_class is not CLeVerRank:
        kwargs["random_state"] = 0
    selector = estimator_class(**kwargs).fit(X)
    assert len(selector.channels_selected_) == 1


def test_clever_rank_is_cumulative_in_k():
    """Increasing K in CLeVer-Rank adds the next ranked channel."""
    X = _make_clever_data()
    selected = [
        set(CLeVerRank(n_channels=k).fit(X).channels_selected_) for k in (1, 2, 3)
    ]
    assert selected[0] < selected[1] < selected[2]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_channels": 0}, "n_channels"),
        ({"n_channels": 7}, "n_channels"),
        ({"n_channels": 1.5}, "n_channels"),
        ({"n_channels": True}, "n_channels"),
        ({"variance_threshold": 0}, "variance_threshold"),
        ({"variance_threshold": 1.1}, "variance_threshold"),
        ({"variance_threshold": np.nan}, "variance_threshold"),
        ({"variance_threshold": "0.8"}, "variance_threshold"),
    ],
)
def test_clever_common_parameter_validation(kwargs, match):
    """Common invalid parameters are rejected."""
    with pytest.raises(ValueError, match=match):
        CLeVerRank(**kwargs).fit(_make_clever_data(n_cases=4))


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"n_init": 0}, "n_init"),
        ({"n_init": 1.0}, "n_init"),
        ({"max_iter": 0}, "max_iter"),
        ({"max_iter": True}, "max_iter"),
        ({"tol": -1e-4}, "tol"),
        ({"tol": np.inf}, "tol"),
        ({"tol": "1e-4"}, "tol"),
    ],
)
def test_clever_clustering_parameter_validation(kwargs, match):
    """Invalid clustering parameters are rejected."""
    with pytest.raises(ValueError, match=match):
        CLeVerCluster(n_channels=2, **kwargs).fit(_make_clever_data(n_cases=4))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_clever_rejects_nonfinite_input(value):
    """Non-finite input is rejected before numerical decomposition."""
    X = _make_clever_data(n_cases=4)
    X[0, 0, 0] = value
    with np.errstate(invalid="ignore"):
        with pytest.raises(ValueError):
            CLeVerRank(n_channels=2).fit(X)


def test_clever_rank_identical_channels():
    """Tied loading norms preserve the original order of identical channels."""
    X = np.repeat(_make_clever_data()[:, :1], 5, axis=1)
    selector = CLeVerRank(n_channels=2).fit(X)
    np.testing.assert_array_equal(selector.channel_ranking_, np.arange(X.shape[1]))
    assert selector.channels_selected_ == [0, 1]


@pytest.mark.parametrize("estimator_class", [CLeVerCluster, CLeVerHybrid])
@pytest.mark.parametrize("n_distinct", [1, 2])
def test_clever_duplicate_loadings_raise_for_empty_clusters(
    estimator_class, n_distinct
):
    """Duplicate loadings share one cluster and the lowest index represents it."""
    signals = np.array([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]])
    repeats = 3
    X = np.repeat(signals[None, :n_distinct], repeats, axis=1)
    fitted = estimator_class(n_channels=n_distinct, random_state=0).fit(X)
    assert fitted.channels_selected_ == list(range(0, X.shape[1], repeats))

    selector = estimator_class(n_channels=n_distinct + 1, random_state=0)
    with pytest.raises(ValueError, match="fewer non-empty clusters"):
        selector.fit(X)
