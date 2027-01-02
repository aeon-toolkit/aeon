# Migrating from sktime

`aeon` began as a [fork of sktime 0.16.0](about.md). The two libraries have
evolved independently. When porting a pipeline, keep the original split and
metric, check the shapes at each step and refit the model. Even when class
names match, defaults and fitted attributes can differ.

## Match the public imports

These are starting points for equivalent tasks in `aeon` 1.7. The paths name
the module and the object to import from it.

| sktime | aeon |
| --- | --- |
| `sktime.datasets.load_gunpoint` | `aeon.datasets.load_gunpoint` |
| `sktime.classification.kernel_based.RocketClassifier` | `aeon.classification.convolution_based.RocketClassifier` |
| `sktime.classification.distance_based.KNeighborsTimeSeriesClassifier` | `aeon.classification.distance_based.KNeighborsTimeSeriesClassifier` |
| `sktime.regression.distance_based.KNeighborsTimeSeriesRegressor` | `aeon.regression.distance_based.KNeighborsTimeSeriesRegressor` |
| `sktime.clustering.k_means.TimeSeriesKMeans` | `aeon.clustering.TimeSeriesKMeans` |
| `sktime.transformations.panel.catch22.Catch22` | `aeon.transformations.collection.feature_based.Catch22` |
| `sktime.forecasting.naive.NaiveForecaster` | `aeon.forecasting.NaiveForecaster` |
| `sktime.forecasting.theta.ThetaForecaster` | `aeon.forecasting.stats.Theta` |
| `sktime.registry.all_estimators` | `aeon.utils.discovery.all_estimators` |

Use `type_filter` in place of sktime's `estimator_types`. Check the capability
tags before converting or padding unequal-length cases.

```python
from aeon.utils.discovery import all_estimators

models = all_estimators(
    type_filter="classifier", tag_filter={"capability:unequal_length": True}
)
print([name for name, cls in models])
```

## Check what each axis means

An sktime `numpy3D` panel already has the aeon collection layout
`(n_cases, n_channels, n_timepoints)`. For nested or multi-indexed pandas data,
preserve case order, channel order and timestamps when converting. For unequal
lengths, use a list of two-dimensional arrays with the same channels in each case.

A two-dimensional array can mean a collection of univariate cases or one
multichannel series. For an equal-length univariate collection, make the
channel axis explicit. The example starts with a two-dimensional view.

```python
from aeon.datasets import load_gunpoint

X, labels = load_gunpoint(split="train")
rows = X[:, 0, :]
collection = rows[:, None, :]
print(collection.shape, len(labels))
```

For a single pandas series, keep the time index for evaluation before calling
`to_numpy()`. For a frame with one channel per column, `frame.to_numpy().T`
gives `(n_channels, n_timepoints)`. Check the estimator's `axis` argument.

## Translate the forecast horizon

In [sktime](https://www.sktime.net/docs/examples/forecasting/), a relative
`fh=[1, 3]` requests two specific future time points. With aeon's non-seasonal
`Theta`, `forecast(y)` fits and predicts the next value. For steps one and three,
forecast the next three values and select the first and third. Both calls below
use the same history.

```python
from aeon.datasets import load_airline
from aeon.forecasting.stats import Theta

y = load_airline()
forecast = Theta().iterative_forecast(y, prediction_horizon=3)
print(Theta().forecast(y), forecast[[0, 2]])
```

Check for `iterative_forecast` on the chosen forecaster. A seasonal
`ThetaForecaster(sp=12)` requires a separate seasonality decision. For a seasonal
baseline, try `NaiveForecaster(strategy="seasonal_last", seasonal_period=12)`.
For point forecasts, compare aligned observations with
`sklearn.metrics.mean_absolute_error`. The `sktime.performance_metrics`
namespace has no direct aeon counterpart.

## Decide which parts to move

- Use [aeon](estimator_selection.md) to compare classifiers, extrinsic
  regressors and clusterers on collections, or to work with distances and
  subsequences.
- Keep [sktime](https://www.sktime.net/docs/examples/forecasting/) steps that
  depend on indexed horizons, hierarchical data or prediction intervals.
- [Darts](https://unit8co.github.io/darts/) supports global models with past
  and future covariates through its `TimeSeries` container.
- [StatsForecast](https://nixtlaverse.nixtla.io/statsforecast/) supports
  fitting statistical models such as AutoARIMA and AutoETS across many series.
