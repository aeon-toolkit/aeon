"""Catch22 test code."""

import numpy as np
import pytest
from numpy import testing

from aeon.datasets import load_basic_motions
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.transformations.collection.feature_based import Catch22
from aeon.utils.numba.general import z_normalise_series_2d, z_normalise_series_3d


def test_catch22_on_basic_motions():
    """Test of Catch22 on basic motions data."""
    X_train, _ = load_basic_motions(split="train")
    indices = [28, 39, 4, 15, 26]
    # fit Catch22 and assert transformed data is the same
    c22 = Catch22(replace_nans=True)
    data = c22.fit_transform(X_train[indices])
    testing.assert_array_almost_equal(data, catch22_basic_motions_data, decimal=4)

    # fit Catch22 with select features and assert transformed data is the same
    c22 = Catch22(replace_nans=True, features=feature_names)
    data = c22.fit_transform(X_train[indices])
    testing.assert_array_almost_equal(
        data,
        catch22_basic_motions_data[:, np.sort(np.r_[0:132:22, 2:132:22, 21:132:22])],
        decimal=4,
    )


def test_catch22_short_on_basic_motions():
    """Test of Catch22 on basic motions data."""
    X_train, _ = load_basic_motions(split="train")
    indices = [28, 39, 4, 15, 26]
    # fit Catch22 and assert transformed data is the same
    c22 = Catch22(features=feature_names_short, replace_nans=True)
    data = c22.fit_transform(X_train[indices])
    testing.assert_array_almost_equal(data, catch22_basic_motions_data, decimal=4)

    # fit Catch22 with select features and assert transformed data is the same
    c22 = Catch22(replace_nans=True, features=feature_names)
    data = c22.fit_transform(X_train[indices])
    testing.assert_array_almost_equal(
        data,
        catch22_basic_motions_data[:, np.sort(np.r_[0:132:22, 2:132:22, 21:132:22])],
        decimal=4,
    )


# Short, full and catch22 v0.x names as listed in catch22 v1.0's featureList.txt,
# in aeon's feature order, written out here rather than taken from the module so
# that a mismatch in its lists is caught.
CATCH22_NAMES = [
    ("mode_5", "DN_HistogramMode_5", "DN_HistogramMode_5"),
    ("mode_10", "DN_HistogramMode_10", "DN_HistogramMode_10"),
    ("acf_timescale", "CO_FirstCrossing_acf_1e_pointOfCrossing", "CO_f1ecac"),
    ("acf_first_min", "CO_FirstMin_ac", "CO_FirstMin_ac"),
    ("ami2", "CO_HistogramAMI_even_5bin_ami2", "CO_HistogramAMI_even_2_5"),
    ("trev", "CO_trev_1_num", "CO_trev_1_num"),
    ("high_fluctuation", "MD_pNN_pnn40", "MD_hrv_classic_pnn40"),
    (
        "stretch_high",
        "SB_BinaryStats_mean_longstretch1",
        "SB_BinaryStats_mean_longstretch1",
    ),
    (
        "transition_variance",
        "SB_TransitionMatrix_quantile_3_ac_sumdiagcov",
        "SB_TransitionMatrix_3ac_sumdiagcov",
    ),
    ("periodicity", "PD_PeriodicityWang_th0_01", "PD_PeriodicityWang_th0_01"),
    (
        "embedding_dist",
        "CO_Embed2_Dist_tau_d_expfit_meandiff",
        "CO_Embed2_Dist_tau_d_expfit_meandiff",
    ),
    (
        "ami_timescale",
        "IN_AutoMutualInfoStats_40_gaussian_fmmi",
        "IN_AutoMutualInfoStats_40_gaussian_fmmi",
    ),
    (
        "whiten_timescale",
        "FC_LocalSimple_mean1_taurat",
        "FC_LocalSimple_mean1_tauresrat",
    ),
    (
        "outlier_timing_pos",
        "DN_OutlierInclude_p_001_mdrmd",
        "DN_OutlierInclude_p_001_mdrmd",
    ),
    (
        "outlier_timing_neg",
        "DN_OutlierInclude_n_001_mdrmd",
        "DN_OutlierInclude_n_001_mdrmd",
    ),
    ("low_freq_power", "SP_Summaries_fft_area_5_1", "SP_Summaries_welch_rect_area_5_1"),
    (
        "stretch_decreasing",
        "SB_BinaryStats_diff_longstretch0",
        "SB_BinaryStats_diff_longstretch0",
    ),
    ("entropy_pairs", "SB_MotifThree_quantile_hh", "SB_MotifThree_quantile_hh"),
    (
        "rs_range",
        "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
        "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
    ),
    (
        "dfa",
        "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
        "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
    ),
    ("median_freq", "SP_Summaries_fft_wq_50", "SP_Summaries_welch_rect_centroid"),
    ("forecast_error", "FC_LocalSimple_mean3_stde", "FC_LocalSimple_mean3_stderr"),
]


def test_catch22_names_cover_all_features():
    """Test that the name list covers every Catch22 feature."""
    for i in range(3):
        assert len({names[i] for names in CATCH22_NAMES}) == 22


@pytest.mark.parametrize("short_name, full_name, legacy_name", CATCH22_NAMES)
def test_catch22_names_select_matching_feature(short_name, full_name, legacy_name):
    """Test that the short, full and catch22 v0.x names select the same feature.

    The feature is also its columns of the full transform, which computes every
    intermediate that features share rather than only those it needs.
    """
    X = make_example_3d_numpy(
        n_cases=4, n_channels=2, n_timepoints=100, random_state=0, return_y=False
    )
    expected = Catch22(features=full_name).fit_transform(X)
    column = [names[0] for names in CATCH22_NAMES].index(short_name)
    testing.assert_array_equal(
        expected, Catch22().fit_transform(X)[:, [column, column + 22]]
    )
    testing.assert_array_equal(Catch22(features=short_name).fit_transform(X), expected)
    if legacy_name == full_name:
        return
    with pytest.warns(FutureWarning, match="catch22 v0.x feature names"):
        c22 = Catch22(features=[legacy_name])
    testing.assert_array_equal(c22.fit_transform(X), expected)


def test_catch22_legacy_short_names_warn():
    """Test that the catch22 v0.x short names select their features with a warning."""
    X = make_example_3d_numpy(
        n_cases=4, n_channels=1, n_timepoints=50, random_state=0, return_y=False
    )
    with pytest.warns(FutureWarning, match="catch22 v0.x feature names"):
        c22 = Catch22(features=["transition_matrix", "centroid_freq"])
    testing.assert_array_equal(
        c22.fit_transform(X),
        Catch22(features=["transition_variance", "median_freq"]).fit_transform(X),
    )


def _reference_series():
    """Return z-normalised series for the catch22 v1.0 reference values."""
    rng = np.random.default_rng(0)
    ar = np.zeros(200)
    for i in range(1, 200):
        ar[i] = 0.8 * ar[i - 1] + rng.standard_normal()
    logistic = np.zeros(100)
    logistic[0] = 0.3
    for i in range(1, 100):
        logistic[i] = 3.9 * logistic[i - 1] * (1 - logistic[i - 1])
    series = [
        rng.standard_normal(300),
        np.cumsum(rng.standard_normal(300)),
        np.sin(2 * np.pi * np.arange(128) / 20) + 0.1 * rng.standard_normal(128),
        ar,
        logistic,
        rng.standard_normal(50),
        # odd length, where periodicity's spline puts its middle break at
        # floor(n / 2) - 1
        np.sin(2 * np.pi * np.arange(111) / 30) + 0.5 * rng.standard_normal(111),
    ]
    return [(s - s.mean()) / s.std(ddof=1) for s in series]


def test_catch22_matches_catch22_v1_reference():
    """Test Catch22 against catch22 v1.0 on z-normalised series.

    The reference values are from pycatch22 1.0.2 (catch22 v1.1.0 C code, the
    same values as v1.0), whose features are all computed on z-normalised series.
    The series of length 50 is too short for the fluctuation analysis features,
    which are masked. The series are z-normalised as catch22 does, so they are not
    normalised again for the outlier features.
    """
    series = _reference_series()
    Xt = Catch22(outlier_norm=False).fit_transform([s.reshape(1, -1) for s in series])
    testing.assert_allclose(Xt, catch22_v1_reference, rtol=1e-6, atol=1e-9)


def test_catch22_masks_constant_series():
    """Test the values of features that cannot be estimated, as in catch22 v1.0."""
    X = np.full((2, 1, 30), 2.5)
    Xt = Catch22(catch24=True).fit_transform(X)
    testing.assert_allclose(Xt[0, :22], catch22_v1_constant_mask, rtol=1e-12)
    testing.assert_array_equal(Xt[:, 22:], [[2.5, 0.0], [2.5, 0.0]])
    Xt = Catch22(mask_nans=False).fit_transform(X)
    assert np.isnan(Xt).all()
    Xt = Catch22(normalise=True).fit_transform(X)
    testing.assert_allclose(Xt[0], catch22_v1_constant_mask, rtol=1e-12)


@pytest.mark.parametrize("as_list", [False, True])
def test_catch22_normalise_computes_features_on_normalised_series(as_list):
    """Test that normalise computes the 22 features on the z-normalised series.

    catch24's mean and standard deviation stay those of the series as given.
    """
    X = 37.5 * make_example_3d_numpy(
        n_cases=4, n_channels=2, n_timepoints=100, random_state=0, return_y=False
    )
    X = X + 1000.0
    if as_list:
        X_in, X_norm = list(X), [z_normalise_series_2d(x) for x in X]
    else:
        X_in, X_norm = X, z_normalise_series_3d(X)
    Xt = Catch22(normalise=True, catch24=True).fit_transform(X_in)
    expected = Catch22(outlier_norm=False).fit_transform(X_norm)
    testing.assert_array_equal(Xt[:, np.r_[0:22, 24:46]], expected)
    testing.assert_allclose(Xt[:, [22, 46]], X.mean(axis=2), rtol=1e-12)
    testing.assert_allclose(Xt[:, [23, 47]], X.std(axis=2, ddof=1), rtol=1e-12)


def test_catch22_normalise_is_scale_invariant():
    """Test that normalised features do not depend on the scale of the series.

    Scaling by a power of two is exact, so the features agree to within rounding.
    """
    X = np.cumsum(np.random.default_rng(0).standard_normal((5, 2, 120)), axis=2)
    Xt = Catch22(normalise=True).fit_transform(X)
    for scale in (2.0**-20, 2.0**20):
        Xt_scaled = Catch22(normalise=True).fit_transform(X * scale)
        testing.assert_allclose(Xt_scaled, Xt, rtol=1e-12, atol=1e-12)


def test_catch22_outlier_norm_matches_normalise():
    """Test that the outlier features are those of the normalised series."""
    X = 37.5 * make_example_3d_numpy(
        n_cases=4, n_channels=2, n_timepoints=100, random_state=0, return_y=False
    )
    features = ["outlier_timing_pos", "outlier_timing_neg"]
    testing.assert_array_equal(
        Catch22(features=features).fit_transform(X + 1000.0),
        Catch22(features=features, normalise=True).fit_transform(X + 1000.0),
    )


def test_catch22_autocorrelation_features_at_extreme_scales():
    """Test that the autocorrelation features do not depend on the series' scale.

    At scales around 1e-200 the autocorrelation's sums of products underflow
    unless the series is rescaled first.
    """
    X = np.cumsum(np.random.default_rng(0).standard_normal((5, 1, 100)), axis=2)
    features = ["acf_timescale", "acf_first_min", "whiten_timescale"]
    # the batched (3D) and per-series (list) paths, each against itself
    for to_input in (np.asarray, list):
        c22 = Catch22(features=features)
        Xt = c22.fit_transform(to_input(X))
        for scale in (2.0**-660, 2.0**600):
            testing.assert_array_equal(c22.fit_transform(to_input(X * scale)), Xt)


def test_catch22_periodicity_short_series():
    """Test that periodicity is 0 for a series too short to have a peak."""
    X = np.array([[[0.0, 1.0]], [[3.0, -1.0]]])
    Xt = Catch22(features=["periodicity"], mask_nans=False).fit_transform(X)
    testing.assert_array_equal(Xt, [[0.0], [0.0]])


def test_catch22_multivariate_matches_each_channel():
    """Test that each channel's features are those of the channel on its own.

    Equal-length collections compute the FFTs of all channels at once.
    """
    X = make_example_3d_numpy(
        n_cases=4, n_channels=3, n_timepoints=65, random_state=0, return_y=False
    )
    Xt = Catch22().fit_transform(X)
    for channel in range(3):
        testing.assert_allclose(
            Xt[:, 22 * channel : 22 * (channel + 1)],
            Catch22().fit_transform(X[:, channel : channel + 1]),
            rtol=1e-9,
            atol=1e-12,
        )


def test_catch22_unequal_length_matches_equal_length():
    """Test that the features of a series do not depend on the collection's lengths.

    Equal-length collections share FFTs, autocorrelations and low-pass filters,
    while unequal-length collections are computed one series at a time. The
    periods make transition_variance downsample the series by different factors.
    """
    rng = np.random.default_rng(0)
    t = np.arange(400)
    X = np.stack(
        [
            np.sin(2 * np.pi * t / period) + 0.1 * rng.standard_normal(400)
            for period in (8, 12, 16, 20, 40)
        ]
    )[:, np.newaxis]
    Xt = Catch22().fit_transform([*X, rng.standard_normal((1, 30))])
    testing.assert_allclose(Xt[:5], Catch22().fit_transform(X), rtol=1e-9, atol=1e-12)


def test_catch22_transform_features_mask():
    """Test that features left out by ``_transform_features`` are 0.

    Interval forests set ``_transform_features`` to compute only the features their
    trees use, by channel and feature.
    """
    X = make_example_3d_numpy(
        n_cases=4, n_channels=3, n_timepoints=100, random_state=0, return_y=False
    )
    keep = np.ones(66, dtype=bool)
    keep[1::2] = False
    c22 = Catch22().fit(X)
    c22._transform_features = keep.tolist()
    Xt = c22.transform(X)
    testing.assert_allclose(
        Xt[:, keep], Catch22().fit_transform(X)[:, keep], rtol=1e-9, atol=1e-12
    )
    testing.assert_array_equal(Xt[:, ~keep], 0)


feature_names = [
    "DN_HistogramMode_5",
    "CO_FirstCrossing_acf_1e_pointOfCrossing",
    "FC_LocalSimple_mean3_stde",
]

feature_names_short = [
    "mode_5",
    "mode_10",
    "acf_timescale",
    "acf_first_min",
    "ami2",
    "trev",
    "high_fluctuation",
    "stretch_high",
    "transition_variance",
    "periodicity",
    "embedding_dist",
    "ami_timescale",
    "whiten_timescale",
    "outlier_timing_pos",
    "outlier_timing_neg",
    "low_freq_power",
    "stretch_decreasing",
    "entropy_pairs",
    "rs_range",
    "dfa",
    "median_freq",
    "forecast_error",
]

catch22_v1_reference = np.array(
    [
        [
            -0.34576104416920583,
            -0.013525686790685942,
            0.599318486155552,
            1.0,
            0.007451369221597871,
            0.3996806257978912,
            1.0,
            6.0,
            0.0011260127589922556,
            7.0,
            0.07937992626203828,
            2.0,
            0.7021942847730976,
            0.040000000000000036,
            -0.06000000000000005,
            0.13261235914457103,
            4.0,
            2.1938381289725926,
            0.6818181818181818,
            0.625,
            1.6566992509164924,
            1.2001688143336264,
        ],
        [
            -0.161588558305692,
            -0.4021408357829558,
            36.23649901149195,
            27.0,
            0.6705814844300307,
            -0.0008125138541330856,
            0.8729096989966555,
            94.0,
            0.0369290573372206,
            90.0,
            0.696019977771796,
            27.0,
            0.020318044757164925,
            -0.5616666666666668,
            0.6666666666666667,
            0.96469993712082,
            7.0,
            1.5920189808744218,
            0.75,
            0.7,
            0.03681553890925539,
            0.2914787868867325,
        ],
        [
            1.1658692938775894,
            1.165869134148125,
            3.7751108725542624,
            10.0,
            0.5591797342175552,
            0.0013487651047606596,
            0.984251968503937,
            10.0,
            0.02746283698664651,
            20.0,
            0.9652800794498536,
            5.0,
            0.9772574548915156,
            0.0234375,
            0.125,
            0.9742973463494978,
            10.0,
            1.6541456288888574,
            0.3684210526315789,
            0.2962962962962963,
            0.2945243112740431,
            0.6105138684099944,
        ],
        [
            0.31486885137124276,
            0.029061673077790395,
            4.266599269733809,
            11.0,
            0.26552734324243493,
            -0.062329008365300975,
            0.9447236180904522,
            20.0,
            0.008607524642510064,
            24.0,
            0.2215315152072845,
            8.0,
            0.12330058644524733,
            -0.39,
            0.22250000000000003,
            0.8248839036984796,
            5.0,
            1.9218789720215137,
            0.40476190476190477,
            0.3142857142857143,
            0.2699806186678728,
            0.7134878734482484,
        ],
        [
            0.9962338666873995,
            1.1405557784023064,
            0.42902010405032365,
            1.0,
            0.6323464645791996,
            -2.7615651464058577,
            1.0,
            6.0,
            0.04241063837023433,
            5.0,
            0.280895394325846,
            2.0,
            0.904016376876699,
            0.020000000000000018,
            0.08000000000000007,
            0.03661099537469148,
            1.0,
            1.7707548853367336,
            0.45714285714285713,
            0.38095238095238093,
            2.2089323345553233,
            1.1232833665998572,
        ],
        [
            0.15371036325605894,
            -0.12434841308788407,
            0.6920210769329324,
            2.0,
            0.07965819315820556,
            -0.8999698341385372,
            0.9795918367346939,
            3.0,
            0.004859086491739552,
            4.0,
            0.170887637297682,
            3.0,
            0.5603531880872205,
            -0.31999999999999995,
            0.1200000000000001,
            0.2241199252685339,
            2.0,
            2.1916007623883256,
            0.5238095238095238,
            1.0,
            1.5707963267948966,
            1.2166009749901077,
        ],
        [
            -0.5216589364040113,
            -0.2718241157763638,
            4.195639788709489,
            2.0,
            0.2120798529253896,
            -0.09153688230612941,
            0.9636363636363636,
            13.0,
            0.034710743801652885,
            3.0,
            0.17279607152150772,
            2.0,
            0.08899854497456336,
            -0.04504504504504503,
            0.0,
            0.684477361811742,
            3.0,
            1.9924365569617448,
            0.6216216216216216,
            0.5,
            0.2454369260617026,
            0.7427950984237168,
        ],
    ]
)
catch22_v1_constant_mask = np.array(
    [
        0.0,
        0.0,
        29.0,
        30.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.1111111111111111,
        0.0,
        727.2442398489336,
        15.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        0.0,
    ]
)

# Both results should be the same
catch22_basic_motions_data = np.array(
    [
        [
            0.8918,
            1.2091,
            1.1428,
            3.0,
            0.0607,
            0.9846,
            0.9192,
            6.0,
            0.0012,
            14.0,
            0.0774,
            2.0,
            0.4762,
            -0.28,
            0.04,
            0.4158,
            4.0,
            2.1111,
            0.3714,
            0.381,
            0.9327,
            1.4028,
            -1.8851,
            -3.4695,
            2.2361,
            6.0,
            0.2545,
            -0.9328,
            0.9192,
            7.0,
            0.0174,
            12.0,
            0.0901,
            3.0,
            0.9146,
            -0.05,
            0.02,
            10.6256,
            7.0,
            1.8395,
            0.2857,
            0.381,
            0.4909,
            3.4997,
            0.065,
            0.2902,
            1.5664,
            5.0,
            0.1039,
            0.1154,
            0.8485,
            8.0,
            0.0075,
            11.0,
            0.0633,
            3.0,
            0.3754,
            -0.78,
            -0.34,
            0.3406,
            8.0,
            2.02,
            0.2857,
            0.381,
            0.6381,
            0.9188,
            0.0216,
            0.0216,
            1.2329,
            7.0,
            0.107,
            -0.0848,
            0.899,
            9.0,
            0.0067,
            13.0,
            0.1695,
            3.0,
            0.2965,
            -0.38,
            0.06,
            0.1938,
            4.0,
            2.028,
            0.3143,
            0.381,
            0.6381,
            0.712,
            0.3028,
            0.1962,
            1.815,
            7.0,
            0.0878,
            0.0199,
            0.8283,
            9.0,
            0.0049,
            14.0,
            0.2737,
            3.0,
            0.5451,
            0.03,
            0.35,
            0.1221,
            7.0,
            1.9645,
            0.2571,
            0.381,
            0.4909,
            0.4579,
            0.5644,
            0.9089,
            2.1736,
            6.0,
            0.1694,
            -0.4162,
            0.9091,
            7.0,
            0.019,
            12.0,
            0.1361,
            3.0,
            0.8642,
            -0.11,
            -0.81,
            1.7181,
            7.0,
            1.8243,
            0.2571,
            0.381,
            0.4909,
            1.4137,
        ],
        [
            0.1467,
            1.7614,
            1.851,
            8.0,
            0.1621,
            159.5298,
            0.9091,
            8.0,
            0.0174,
            4.0,
            0.0159,
            5.0,
            0.2054,
            -0.15,
            0.01,
            32.285,
            7.0,
            1.9703,
            0.4571,
            0.381,
            0.4909,
            7.0913,
            -1.031,
            0.5692,
            1.3705,
            3.0,
            0.0345,
            -298.4341,
            0.9091,
            12.0,
            0.0082,
            9.0,
            0.0124,
            4.0,
            0.3783,
            0.2,
            -0.37,
            18.3029,
            6.0,
            2.05,
            0.2571,
            0.5238,
            0.7363,
            7.4417,
            0.1721,
            -1.3777,
            1.2531,
            3.0,
            0.1086,
            91.0107,
            0.9091,
            12.0,
            0.0086,
            14.0,
            0.0093,
            4.0,
            0.3159,
            -0.23,
            0.06,
            14.3938,
            4.0,
            2.0261,
            0.5429,
            0.381,
            0.7854,
            6.5036,
            -0.2157,
            -1.7152,
            1.6441,
            5.0,
            0.0788,
            4.1153,
            0.899,
            12.0,
            0.0069,
            15.0,
            0.0217,
            3.0,
            0.2651,
            0.06,
            -0.235,
            7.1407,
            6.0,
            2.0299,
            0.5714,
            0.381,
            0.6872,
            4.2472,
            0.6855,
            -0.1177,
            1.2534,
            4.0,
            0.0403,
            3.2192,
            0.8687,
            13.0,
            0.0061,
            7.0,
            0.0213,
            2.0,
            0.4887,
            0.2,
            0.3,
            1.6007,
            4.0,
            2.0393,
            0.4857,
            0.619,
            0.8345,
            3.0112,
            -1.5437,
            0.0972,
            1.1481,
            5.0,
            0.0088,
            119.5049,
            0.8889,
            7.0,
            0.0044,
            9.0,
            0.0117,
            3.0,
            0.296,
            -0.14,
            -0.04,
            7.3076,
            8.0,
            1.9938,
            0.2857,
            0.5238,
            0.6872,
            5.194,
        ],
        [
            -0.2176,
            -0.252,
            0.9342,
            6.0,
            0.0463,
            -0.0018,
            0.697,
            6.0,
            0.0062,
            20.0,
            0.7548,
            3.0,
            0.2779,
            -0.13,
            -0.34,
            0.0081,
            4.0,
            2.1532,
            0.2571,
            0.4286,
            0.8836,
            0.1514,
            0.2537,
            0.3414,
            1.8247,
            5.0,
            0.1134,
            0.0234,
            0.8586,
            7.0,
            0.0099,
            11.0,
            0.5267,
            3.0,
            0.9647,
            -0.14,
            -0.01,
            0.1288,
            7.0,
            1.9707,
            0.2571,
            0.619,
            0.589,
            0.4569,
            -0.045,
            -0.0049,
            1.1595,
            3.0,
            0.1093,
            -0.0013,
            0.6162,
            8.0,
            0.0008,
            0.0,
            0.5511,
            2.0,
            0.7039,
            -0.91,
            -0.22,
            0.0037,
            5.0,
            2.1071,
            0.2571,
            0.381,
            0.9327,
            0.1488,
            -0.0368,
            -0.0176,
            1.8915,
            5.0,
            0.1157,
            -0.0,
            0.3939,
            10.0,
            0.0067,
            0.0,
            1.9541,
            3.0,
            0.3132,
            -0.39,
            -0.08,
            0.0041,
            6.0,
            1.988,
            0.2571,
            0.619,
            0.589,
            0.0774,
            0.02,
            0.0044,
            1.7819,
            5.0,
            0.0297,
            -0.0,
            0.2424,
            7.0,
            0.0058,
            0.0,
            3.1794,
            3.0,
            0.3178,
            -0.08,
            0.03,
            0.0013,
            6.0,
            2.0592,
            0.2571,
            0.619,
            0.589,
            0.0469,
            -0.0914,
            -0.1258,
            1.9983,
            5.0,
            0.0346,
            0.0001,
            0.7071,
            10.0,
            0.0132,
            11.0,
            2.7264,
            3.0,
            0.9286,
            -0.2,
            0.12,
            0.0212,
            7.0,
            1.8857,
            0.2571,
            0.4286,
            0.589,
            0.1728,
        ],
        [
            14.753,
            12.6115,
            1.3139,
            5.0,
            0.2002,
            611.2311,
            0.8485,
            7.0,
            0.0037,
            8.0,
            0.0125,
            2.0,
            0.7536,
            -0.07,
            -0.17,
            8.3186,
            5.0,
            2.074,
            0.2571,
            0.4286,
            0.7363,
            15.2468,
            -8.7478,
            -11.0416,
            1.2448,
            4.0,
            0.1745,
            -666.9228,
            0.8586,
            5.0,
            0.0036,
            8.0,
            0.0063,
            2.0,
            0.7672,
            0.08,
            -0.01,
            5.3016,
            5.0,
            2.0277,
            0.2571,
            0.619,
            0.7363,
            16.1192,
            -1.1495,
            -3.2478,
            0.8858,
            2.0,
            0.0491,
            3.9326,
            0.8586,
            8.0,
            0.0012,
            4.0,
            0.0362,
            3.0,
            0.5802,
            -0.02,
            -0.12,
            1.7627,
            7.0,
            2.1678,
            0.7429,
            0.381,
            1.4726,
            3.3443,
            0.0945,
            -1.7292,
            0.9238,
            3.0,
            0.0705,
            13.9244,
            0.8586,
            4.0,
            0.0007,
            9.0,
            0.0423,
            2.0,
            0.5153,
            0.06,
            0.12,
            0.5924,
            6.0,
            2.159,
            0.2571,
            0.4762,
            0.8836,
            2.8217,
            -0.2413,
            -0.7284,
            1.124,
            4.0,
            0.125,
            -0.314,
            0.8384,
            5.0,
            0.0049,
            9.0,
            0.0219,
            2.0,
            0.5367,
            -0.05,
            -0.1,
            0.2086,
            7.0,
            2.0799,
            0.2571,
            0.5714,
            0.7363,
            2.9013,
            -0.2211,
            0.9037,
            1.473,
            4.0,
            0.2418,
            -63.8967,
            0.8586,
            5.0,
            0.0024,
            9.0,
            0.0481,
            2.0,
            0.9095,
            0.01,
            0.04,
            1.3957,
            5.0,
            1.9508,
            0.2571,
            0.381,
            0.7363,
            7.0449,
        ],
        [
            -0.0619,
            0.1991,
            1.2578,
            4.0,
            0.1038,
            1.2447,
            0.899,
            5.0,
            0.0021,
            7.0,
            0.0967,
            2.0,
            0.4906,
            0.025,
            -0.14,
            0.501,
            6.0,
            2.0694,
            0.4286,
            0.381,
            0.8836,
            1.5288,
            -3.0176,
            -3.5235,
            2.5291,
            7.0,
            0.2406,
            -1.2227,
            0.9091,
            8.0,
            0.0207,
            14.0,
            0.1324,
            3.0,
            0.9803,
            0.0,
            0.1,
            7.6385,
            7.0,
            1.7908,
            0.3143,
            0.381,
            0.4418,
            2.509,
            -0.519,
            -0.6649,
            2.0582,
            6.0,
            0.1336,
            -0.0086,
            0.8384,
            14.0,
            0.0115,
            14.0,
            0.2655,
            3.0,
            0.5777,
            -0.13,
            0.29,
            0.3096,
            5.0,
            1.9083,
            0.2857,
            0.381,
            0.4418,
            0.669,
            -0.2996,
            -0.0955,
            2.0035,
            8.0,
            0.1027,
            -0.1388,
            0.8384,
            7.0,
            0.0165,
            15.0,
            0.2,
            3.0,
            0.4231,
            0.18,
            0.22,
            0.379,
            6.0,
            1.9425,
            0.2857,
            0.381,
            0.4418,
            0.7113,
            -0.3873,
            0.4293,
            2.5648,
            7.0,
            0.245,
            0.0065,
            0.8081,
            8.0,
            0.0211,
            14.0,
            0.5278,
            4.0,
            0.9445,
            0.11,
            0.285,
            0.2719,
            9.0,
            1.7748,
            0.2571,
            0.381,
            0.4418,
            0.4799,
            -0.9868,
            -1.4515,
            2.5809,
            7.0,
            0.2166,
            -0.0475,
            0.8687,
            8.0,
            0.0207,
            14.0,
            0.3537,
            4.0,
            0.9287,
            -0.04,
            0.08,
            1.5658,
            7.0,
            1.7784,
            0.2857,
            0.381,
            0.4418,
            1.1302,
        ],
    ]
)


def test_catch22_float32_output_dtype():
    """Test Catch22 does not raise on float32 input with outlier features.

    Regression test: the outlier_series placeholder in _transform_case_numba was
    hardcoded to float64, which numba's nopython mode could not unify with a
    float32 z-normalised series produced for features 13/14 (outlier_include /
    outlier_include_n), raising a TypingError for float32 input.
    """
    X = make_example_3d_numpy(
        n_cases=6, n_channels=1, n_timepoints=40, random_state=0, return_y=False
    ).astype(np.float32)

    # outlier_norm=True exercises the fixed code path (features 13/14)
    c22 = Catch22(outlier_norm=True, replace_nans=True)
    result = c22.fit_transform(X)
    assert result.shape == (6, 22)
    assert result.dtype == np.float32

    # outlier_norm=False takes the other branch -- should still work
    c22_no_norm = Catch22(outlier_norm=False, replace_nans=True)
    result_no_norm = c22_no_norm.fit_transform(X)
    assert result_no_norm.shape == (6, 22)
    assert result_no_norm.dtype == np.float32
