# Choosing an estimator

Start with the output you need. For example, predicting a patient's recovery
time from a recording is extrinsic regression. Predicting the next reading on
the same monitor is forecasting.

## One result per case

Use an array shaped `(n_cases, n_channels, n_timepoints)`. For unequal lengths,
use a list of arrays shaped `(n_channels, n_timepoints)` and check the
[estimator overview](estimator_overview.md) for support.

| Goal | Starting point | When to reconsider |
| --- | --- | --- |
| Predict a class | `RocketClassifier` uses random convolutional features | Try a DTW nearest neighbour on small datasets with shifts in time. |
| Predict a number | `KNeighborsTimeSeriesRegressor` uses similar training cases | For large training sets, consider `RocketRegressor` to avoid comparing each query with every case. |
| Group unlabelled cases | `TimeSeriesKMeans` with Euclidean distance for aligned series | When timing varies, compare with an elastic distance and a compatible averaging method. |

### Classification with ROCKET

Use the supplied train and test splits. The score here is test accuracy.

```python
from aeon.classification.convolution_based import RocketClassifier
from aeon.datasets import load_gunpoint

X, y = load_gunpoint(split="train")
X_test, y_test = load_gunpoint(split="test")
print(RocketClassifier(random_state=42).fit(X, y).score(X_test, y_test))
```

### Extrinsic regression with nearest neighbours

Each case has a single numeric target. Here the predictions follow the order of
the test cases.

```python
from aeon.datasets import load_covid_3month
from aeon.regression.distance_based import KNeighborsTimeSeriesRegressor

X, y = load_covid_3month(split="train")
X_test, _ = load_covid_3month(split="test")
print(KNeighborsTimeSeriesRegressor(distance="dtw").fit(X, y).predict(X_test)[:3])
```

### Clustering unlabelled cases

Cluster numbers are arbitrary. Compare partitions with a measure such as the
Rand index if you have reference labels.

```python
from aeon.clustering import TimeSeriesKMeans
from aeon.datasets import load_gunpoint

X, _ = load_gunpoint()
model = TimeSeriesKMeans(
    2, distance="euclidean", averaging_method="mean", random_state=42
)
print(model.fit_predict(X)[:10])
```

## One series or a query

A univariate series has shape `(n_timepoints,)`. For multiple channels, check
which axis the estimator uses for time.

| Goal | Starting point | Decision to make |
| --- | --- | --- |
| Predict future values | `ETS` models level, trend and seasonality | Set the seasonal period, and compare with a seasonal `NaiveForecaster`. |
| Score unusual observations | `KMeansAD` compares windows with cluster centres | Choose a window that spans the pattern of interest. |
| Locate changes in behaviour | `ClaSPSegmenter` finds boundaries between regimes | Set the number of change points you want to investigate. |
| Find a matching window | `MASS` searches a collection for a query | For complete series, use `NaiveSeriesSearch`. |

### Forecasting the next 12 months

Hold back the last 12 months for evaluation. The series has a yearly cycle, so use
a seasonal model. Compare its mean absolute error with a baseline that repeats the
last observed year. A model that does not beat this baseline is not worth using.

```python
from aeon.datasets import load_airline
from aeon.forecasting import NaiveForecaster
from aeon.forecasting.stats import ETS

y = load_airline()
y_train, y_test = y[:-12], y[-12:]
ets = ETS(trend_type="additive", seasonality_type="additive", seasonal_period=12)
naive = NaiveForecaster(strategy="seasonal_last", seasonal_period=12)
for model in (ets, naive):
    forecast = model.iterative_forecast(y_train, prediction_horizon=12)
    print(type(model).__name__, abs(y_test - forecast).mean())
```

### Scoring unusual observations

The index of the highest score is a candidate for inspection. A decision
threshold requires separate validation.

```python
from aeon.anomaly_detection.series.distance_based import KMeansAD
from aeon.datasets import load_airline

y = load_airline()
scores = KMeansAD(window_size=12, random_state=42).fit_predict(y)
print(scores.argmax())
```

### Locating a change point

Ask for one change point and inspect the observations on either side.

```python
from aeon.datasets import load_airline
from aeon.segmentation import ClaSPSegmenter

y = load_airline()
changes = ClaSPSegmenter(n_cps=1).fit_predict(y)
print(changes)
```

### Searching for a matching window

Fit on a collection and query with a single window shaped `(n_channels, length)`.
Each match gives the case index and start position, with its distance.

```python
from aeon.datasets import load_gunpoint
from aeon.similarity_search.subsequence import MASS

X, _ = load_gunpoint(split="train")
indices, distances = MASS(length=20).fit(X[1:]).predict(X[0, :, :20], k=1)
print(indices, distances)
```
