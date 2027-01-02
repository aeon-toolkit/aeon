"""Tests for DownsampleTransformer."""

import numpy as np
import pytest

from aeon.transformations.collection import DownsampleTransformer

# list of 2D numpy arrays, unequal lengths
X = [
    np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]]),
    np.array([[10, 20, 30, 40, 50, 60, 70, 80], [100, 90, 80, 70, 60, 50, 40, 30]]),
]

test_cases = [
    (
        10,  # source_sfreq
        5,  # target_sfreq
        0.5,  # proportion
        X,  # X
        [
            np.array([[1, 3, 5, 7, 9], [10, 8, 6, 4, 2]]),
            np.array([[10, 30, 50, 70], [100, 80, 60, 40]]),
        ],  # X_expected
    ),
    (
        9,
        3,
        2 / 3,
        X,
        [
            np.array([[1, 4, 7, 10], [10, 7, 4, 1]]),
            np.array([[10, 40, 70], [100, 70, 40]]),
        ],
    ),
    (
        10,
        2,
        0.8,
        X,
        [
            np.array([[1, 6], [10, 5]]),
            np.array([[10, 60], [100, 50]]),
        ],
    ),
]


@pytest.mark.parametrize("downsample_by", ["frequency", "proportion"])
@pytest.mark.parametrize(
    "source_sfreq, target_sfreq, proportion, X, X_expected", test_cases
)
def test_downsample_series(
    downsample_by, source_sfreq, target_sfreq, proportion, X, X_expected
):
    """Test the downsampling of a time series."""
    if downsample_by == "frequency":
        transformer = DownsampleTransformer(
            downsample_by="frequency",
            source_sfreq=source_sfreq,
            target_sfreq=target_sfreq,
        )
    elif downsample_by == "proportion":
        transformer = DownsampleTransformer(
            downsample_by="proportion", proportion=proportion
        )

    X_downsampled = transformer.fit_transform(X)

    assert isinstance(X_downsampled, list)
    for idx in range(len(X_downsampled)):
        np.testing.assert_array_equal(X_expected[idx], X_downsampled[idx])


def test_value_errors():
    """Test DowmsampleTransformer ValueErrors."""
    # default initialization
    rng = np.random.default_rng(seed=0)
    X = rng.random((32, 1000))
    transformer = DownsampleTransformer()
    transformer.fit_transform(X)

    # invalid initializations
    with pytest.raises(
        ValueError, match='downsample_by must be either "frequency" or "proportion"'
    ):
        transformer = DownsampleTransformer(downsample_by="invalid")
        transformer.fit_transform(X)

    with pytest.raises(ValueError, match="source_sfreq must be > target_sfreq"):
        transformer = DownsampleTransformer(
            downsample_by="frequency", source_sfreq=1.0, target_sfreq=2.0
        )
        transformer.fit_transform(X)

    with pytest.raises(
        ValueError, match="proportion must be provided and between 0-1."
    ):
        transformer = DownsampleTransformer(downsample_by="proportion", proportion=1)
        transformer.fit_transform(X)

    with pytest.raises(
        ValueError, match="proportion must be provided and between 0-1."
    ):
        transformer = DownsampleTransformer(downsample_by="proportion", proportion=0)
        transformer.fit_transform(X)

    with pytest.raises(
        ValueError, match="source_sfreq and target_sfreq must be strictly positive."
    ):
        DownsampleTransformer(
            downsample_by="frequency", source_sfreq=10, target_sfreq=0
        ).fit_transform(X)


@pytest.mark.parametrize(
    "params",
    [
        {"downsample_by": "proportion", "proportion": 0.1},
        {"downsample_by": "proportion", "proportion": 0.6},
        {"downsample_by": "proportion", "proportion": np.float16(0.05)},
        {"downsample_by": "frequency", "source_sfreq": 250, "target_sfreq": 100},
        {"downsample_by": "frequency", "source_sfreq": 1000, "target_sfreq": 256},
        {
            "downsample_by": "frequency",
            "source_sfreq": np.float16(1000),
            "target_sfreq": np.float16(256),
        },
        {"downsample_by": "frequency", "source_sfreq": 10, "target_sfreq": 3},
    ],
)
def test_unachievable_ratios_raise(params):
    """Non-integral decimation ratios must raise ValueError instead of truncating."""
    with pytest.raises(ValueError, match="not achievable") as exc_info:
        DownsampleTransformer(**params).fit_transform(X)
    if params["downsample_by"] == "proportion":
        assert f"proportion of {params['proportion']:.6g}" in str(exc_info.value)


def test_float32_parameters():
    """Float32 frequency and proportion inputs should respect float32 precision."""
    t_prop = DownsampleTransformer(
        downsample_by="proportion", proportion=np.float32(0.8)
    )
    res_prop = t_prop.fit_transform(X)

    t_freq = DownsampleTransformer(
        downsample_by="frequency",
        source_sfreq=np.float32(10.0),
        target_sfreq=np.float32(2.0),
    )
    res_freq = t_freq.fit_transform(X)

    expected = [
        np.array([[1, 6], [10, 5]]),
        np.array([[10, 60], [100, 50]]),
    ]
    for idx in range(len(expected)):
        np.testing.assert_array_equal(expected[idx], res_prop[idx])
        np.testing.assert_array_equal(expected[idx], res_freq[idx])

    t_high_prop = DownsampleTransformer(
        downsample_by="proportion", proportion=np.float32(0.999)
    )
    X_long = np.arange(1001, dtype=float).reshape(1, 1, 1001)
    res_high_prop = t_high_prop.fit_transform(X_long)
    np.testing.assert_array_equal(res_high_prop, np.array([[[0.0, 1000.0]]]))
