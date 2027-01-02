# Getting Started

Each example below runs independently. See the [installation guide](installation.md)
for help installing `aeon`.

We assume basic familiarity with the [`scikit-learn`](https://scikit-learn.org/stable/index.html)
package. If you want help with `scikit-learn` you may want to view
[their getting started guides](https://scikit-learn.org/stable/getting_started.html).

`aeon` is an open-source toolkit for learning from time series. It provides access to
the very latest algorithms for time series machine learning, in addition to a range of
classical techniques for the following learning tasks:

- [**Classification**](api_reference/classification), where a collection of time series
  labelled with a discrete value is used to train a model to predict unseen cases
  ([more details](examples/classification/classification)).
- [**Regression**](api_reference/regression), where a collection of time series
  labelled with a continuous value is used to train a model to predict unseen cases
  ([more details](examples/regression/regression)).
- [**Clustering**](api_reference/clustering), where a collection of time series without
  any labels are used to train a model to label cases
  ([more details](examples/clustering/clustering)).
- [**Similarity search**](api_reference/similarity_search), where the goal is to find
  nearest neighbours among subsequences or whole series within a collection of time
  series in an efficient way.
  ([more details](examples/similarity_search/similarity_search)).
- [**Anomaly detection**](api_reference/anomaly_detection), where the goal is to find
  values or areas of a single time series that are not representative of the whole series.
- [**Forecasting**](api_reference/forecasting.rst), where the goal is to predict future values
  of a single time series
  ([more details](examples/forecasting/forecasting)).
- [**Segmentation**](api_reference/segmentation), where the goal is to split a single time
  series into regions that are dissimilar to each other
  ([more details](examples/segmentation/segmentation)).

`aeon` also provides core modules that are used by the modules above:

- [**Transformations**](api_reference/transformations), where either a single series or collection is
  transformed into a different representation or domain. ([more details](examples/transformations/transformations)).
- [**Distances**](api_reference/distances), which measure the dissimilarity between two time series or
  collections of series and include functions to align series ([more details](examples/distances/distances)).
- [**Networks**](api_reference/networks), provides core models for deep learning for all time series tasks
  ([more details](examples/networks/deep_learning)).

There are dedicated notebooks going into more detail for each of these modules. This
guide is meant to give you the briefest of introductions to the main concepts and
code for each task to get started. For more information on the variety of
estimators available for each task, see the links above, the [API](api_reference.md) and
[examples](examples.md) pages.

## A Single Time Series

A time series is a series of real valued data assumed to be ordered. A univariate
time series has a single value at each time point. For example,
the heartbeat ECG reading from a single sensor or the number of passengers using an
airline per month would form a univariate series. Single time series are stored
by default in a `np.ndarray` (which we try to use internally whenever possible).
We can also handle `pd.Series` and `pd.DataFrame` objects as inputs, but these may be
converted to `np.ndarray` internally. The airline series is a classic example of a
univariate series from the forecasting domain. The series is the monthly totals of
international airline passengers, 1949 to 1960, in thousands.

```{code-block} python
from aeon.datasets import load_airline

y = load_airline()  # load an example univariate series as an array
print(y[:5])  # first five time points
```

A multivariate time series is made up of multiple series or channels, where each
observation is a vector of related recordings in the same time index. An example
would be a motion trace from a smartwatch with at least three dimensions (X,Y,Z
coordinates), or multiple financial statistics recorded over time. Single
multivariate series input typically follows the shape `(n_channels, n_timepoints)` by
default. Algorithms may have an `axis` parameter to change this, where `axis=1` assumes
the default shape and is the default setting, and `axis=0` assumes the shape
`(n_timepoints, n_channels)`.

```{code-block} python
from aeon.datasets import load_uschange

data = load_uschange()  # load an example multivariate series
print(data[:, :5])  # all channels, first five time points
```

We commonly refer to the number of observations for a time series as `n_timepoints`.
If a series is multivariate, we refer to the dimensions as channels
(to avoid confusion with the dimensions of array) and in code use `n_channels`. So
the US Change data loaded above has five channels and 187 time points. For more
details on our provided datasets and on how to load data into aeon compatible data
structures, see our [datasets](examples/datasets/datasets) notebooks.

## Single Series Modules

Different `aeon` modules work with individual series or collections of series.
The examples below use a single series for anomaly detection, forecasting and
segmentation. Some anomaly detectors also work on collections. A distance
function compares two series.

### Anomaly Detection

Anomaly detection (AD) is the process of identifying observations that are significantly
different from the rest of the data. STOMP compares each window with its nearest
non-trivial match. Here a window spans 12 months. Higher scores indicate more
unusual observations. Install the optional dependency with `pip install stumpy`
before running this [anomaly detection](examples/anomaly_detection/anomaly_detection) example.

```{code-block} python
from aeon.anomaly_detection.series.distance_based import STOMP
from aeon.datasets import load_airline

y = load_airline()
scores = STOMP(window_size=12).fit_predict(y)
print(scores.shape)  # one score per month
```

### Forecasting

A forecaster uses past observations to predict future values. The non-seasonal
Theta method uses Numba to fit a trend and a smoothed level. Use `forecast` for
the next month or `iterative_forecast` for all 12 months of the next year.

```{code-block} python
from aeon.datasets import load_airline
from aeon.forecasting.stats import Theta

y = load_airline()
model = Theta()
next_month = model.forecast(y)
next_year = model.iterative_forecast(y, prediction_horizon=12)
print(next_month, next_year)
```

### Segmentation

Time series segmentation (TSS) is the process of dividing a time series into
segments or regions that are dissimilar to each other. This could, for
example, be the problem of splitting the motion trace from a smartwatch into
different activities such as walking, running, and sitting. It is closely related to
the field of change point detection, which is a term used more in the statistics
literature.

```{code-block} python
from aeon.datasets import load_airline
from aeon.segmentation import ClaSPSegmenter

series = load_airline()
changes = ClaSPSegmenter(n_cps=1).fit_predict(series)
print(changes)  # estimated change point
```

### Distances

Dynamic time warping (DTW) aligns two series before measuring their dissimilarity.
It can compare multivariate series of different lengths, such as the first two
recordings in Japanese Vowels.

```{code-block} python
from aeon.datasets import load_japanese_vowels
from aeon.distances import dtw_distance

X, y = load_japanese_vowels()
print(dtw_distance(X[0], X[1]))
```

## Collections of Time Series

The default storage for collections of time series is a 3D `np.ndarray`.
If `n_timepoints` varies between cases, we store a collection in a `list` of
`np.ndarray` arrays, each with the same number of channels. We do not have the
capability to use collections of time series with varying numbers of channels.
We also assume series length is always the same for all channels of a single series.

```{code-block} python
from aeon.datasets import load_italy_power_demand

X, y = load_italy_power_demand()  # load an example univariate collection
print(X.shape)
print(X[:5, :, :5])
print(y[:5])
```

We use the terms case and instance interchangeably when referring to a single time
series contained in a collection. The size of a time series collection is referred to as
`n_cases` in code. Collections have the shape `(n_cases, n_channels, n_timepoints)`.

We recommend storing collections in a 3D `np.ndarray` even if each time series is
univariate (i.e. `n_channels == 1`). Collection estimators will work with 2D input of
shape `(n_cases, n_timepoints)` as you would expect from `scikit-learn`, but it is
possible to confuse a collection of univariate series of shape `(n_cases, n_timepoints)`
with a single multivariate series of shape `(n_channels, n_timepoints)`. This potential
confusion is one reason we make the distinction between series and collection
estimators.

```{code-block} python
from aeon.datasets import (
    load_basic_motions,
    load_japanese_vowels,
    load_pickup_gesture_wiimoteZ,
)

X2, y2 = load_basic_motions()  # example equal length multivariate collection
print(X2.shape)
X3, y3 = load_pickup_gesture_wiimoteZ()  # unequal length, univariate
print(type(X3))
print(len(X3))
print(X3[0].shape)
X4, y4 = load_japanese_vowels()  # example unequal length multivariate collection
print(len(X4))
print(X4[0].shape)
```

## Collection based modules

The estimators in the `classification`, `regression` and `clustering` modules learn
from collections of time series (they inherit from the class
`BaseCollectionEstimator`). Collections of time series will often be accompanied by an
array of target variables for supervised learning. The module `similarity_search` also
works with collections of time series.

Collection estimators closely follow the `scikit-learn` estimator interface, using
`fit`, `predict`, `transform`, `predict_proba`, `fit_predict` and `fit_transform`
where appropriate. They are also designed to work directly with `scikit-learn`
functionality for model evaluation, parameter searching and pipelines where
appropriate.

### Classification

Time series classification (TSC) involves training a model on a labelled collection
of time series. The labels, referred to as `y` in code, should be a `numpy` array of
type `int` or `str`.

The classification estimator interface should be familiar if you have worked with
`scikit-learn`. In this example we fit a {py:class}`~aeon.classification.distance_based.KNeighborsTimeSeriesClassifier`
with dynamic time warping (DTW) on our example data.

```{code-block} python
import numpy as np
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier

X = [
    [[1, 2, 3, 4, 5, 6, 7]],  # 3D array example (univariate)
    [[4, 4, 4, 5, 6, 7, 3]],
]  # two cases, one channel, seven time points
y = [0, 1]  # class labels for each sample
X = np.array(X)
y = np.array(y)
clf = KNeighborsTimeSeriesClassifier(distance="dtw")
clf.fit(X, y)  # fit the classifier on train data
X_test = np.array([[2, 2, 2, 2, 2, 2, 2], [4, 4, 4, 4, 4, 4, 4]])
print(clf.predict(X_test))  # make class predictions on new data
```

Once the classifier has been fit using the training data and class labels, we can
predict the labels for new cases. Like `scikit-learn`, `predict_proba` methods are
available to predict class probabilities and a `score` method is present to
calculate accuracy on new data.

### Regression

Time series regression assumes that the target variable is not a discrete label as
with classification, but is instead a continuous variable, or target variable. The
same input data considerations apply from the
classification section, and the modules function similarly. The target variable
should be a `numpy` array of type `float`.

Time series regression is a term commonly used in forecasting when used in
conjunction with a sliding
window. However, the term also includes "time series extrinsic regression" where the
target variable is not future values but some external variable.
In the following example we use a {py:class}`~aeon.regression.distance_based.KNeighborsTimeSeriesRegressor`
on an example time series regression problem called [Covid3Month](https://zenodo.org/record/3902690).

```{code-block} python
from aeon.regression.distance_based import KNeighborsTimeSeriesRegressor
from aeon.datasets import load_covid_3month
from sklearn.metrics import mean_squared_error

X_train, y_train = load_covid_3month(split="train")
X_test, y_test = load_covid_3month(split="test")
reg = KNeighborsTimeSeriesRegressor(distance="dtw")
reg.fit(X_train, y_train)  # fit the regressor on train data
y_pred = reg.predict(X_test)  # predict continuous values on new data
print(y_pred[:6])
print(mean_squared_error(y_test, y_pred))
```

### Clustering

Like classification and regression, time series clustering (TSCL) aims to follow the
`scikit-learn` interface where possible. The same input data format is used as in
the TSC and TSER modules. This example fits a {py:class}`~aeon.clustering.TimeSeriesKMeans`
clusterer on the [ArrowHead](https://www.timeseriesclassification.com/datasets/ArrowHead/) dataset.

```{code-block} python
from aeon.clustering import TimeSeriesKMeans
from aeon.datasets import load_arrow_head
from sklearn.metrics import rand_score

X, y = load_arrow_head()
kmeans = TimeSeriesKMeans(
    n_clusters=3, distance="euclidean", averaging_method="mean", random_state=42
)
kmeans.fit(X)
print(kmeans.labels_[:10])
print(rand_score(y, kmeans.labels_))
```

After calling `fit`, the `labels_` attribute contains the cluster labels for
each time series. The `predict` method can be used to predict the cluster labels for
new data.

### Similarity Search

The similarity search module in `aeon` offers a set of estimators to solve tasks
related to time series similarity search. The estimators can be used standalone for
data analysis purposes or as parts of pipelines, to perform other tasks such as
classification or clustering.

The module supports two types of search.

- **Subsequence search**: Finding nearest neighbours among subsequences of time series
- **Whole series search**: Finding nearest neighbours among complete time series

The estimators inherit from {py:class}`~aeon.similarity_search.BaseSimilaritySearch`,
with specific base classes for {py:class}`~aeon.similarity_search.subsequence.BaseSubsequenceSearch`
and {py:class}`~aeon.similarity_search.whole_series.BaseWholeSeriesSearch`.
The subsequence family includes `NaiveSubsequenceSearch` and `MASS` in
`aeon.similarity_search.subsequence`, while the whole-series family includes
`NaiveSeriesSearch` and the approximate `SimHashIndexANN` in
`aeon.similarity_search.whole_series`.

All estimators use a `fit` and `predict` interface, where `predict` outputs both the
indexes of the neighbours and a distance or similarity measure linked to them.
For example, using `MASS` to find nearest neighbour subsequences:

```{code-block} python
import numpy as np
from aeon.similarity_search.subsequence import MASS

X = np.array([[[1, 1, 2, 4, 6, 6, 7, 5, 3, 2]]])  # collection to search in
q = np.array([[0, 1, 2, 2]])  # query subsequence of length 4
snn = MASS(length=4).fit(X)  # 4 is the length of the subsequences
indexes, distances = snn.predict(q, k=1)  # find best match
print(indexes, distances)
```

- The database passed to `fit` is a collection of shape
`(n_cases, n_channels, n_timepoints)`, while the query passed to `predict` is a single
series of shape `(n_channels, length)`.
- The output of `predict` gives the `(case, timestamp)` indexes of the best matching
subsequences in the fitted collection and their distances to the query.

To search over whole series rather than subsequences, use an estimator from
`aeon.similarity_search.whole_series` such as `NaiveSeriesSearch`. Here the query is a
complete series and `predict` returns the indexes of the nearest whole series in the
collection:

```{code-block} python
import numpy as np
from aeon.similarity_search.whole_series import NaiveSeriesSearch

X = np.array([[[1, 2, 3, 4, 5]], [[1, 1, 2, 4, 6]], [[5, 4, 3, 2, 1]]])
q = np.array([[1, 2, 3, 4, 5]])  # query series of the same length
wnn = NaiveSeriesSearch().fit(X)
indexes, distances = wnn.predict(q, k=1)  # find the closest whole series
print(indexes, distances)
```

For more examples and use cases you can check the example section of the module,
starting with the general [similarity search notebook](examples/similarity_search/similarity_search)

## Transformers

We split transformers into two categories: those that transform single time series
and those that transform a collection.

### Transformers for Single Time Series

Transformers inheriting from the {py:class}`~aeon.transformations.series.base.BaseSeriesTransformer`
in the `aeon.transformations.series` package transform a single (possibly multivariate)
time series into a different time series or a feature vector.

The following example shows how to use the
{py:class}`~aeon.transformations.series.AutoCorrelationSeriesTransformer`
class to extract the autocorrelation terms of a time series.

```{code-block} python
from aeon.transformations.series import AutoCorrelationSeriesTransformer
from aeon.datasets import load_airline

acf = AutoCorrelationSeriesTransformer()
y = load_airline()  # load single series airline dataset
res = acf.fit_transform(y)
print(res[0][:5])
```

### Transformers for Collections of Time Series

The `aeon.transformations.collection` module contains a range of transformers for
collections of time series. These do not allow for single series input,
treat 2D input types as a collection of univariate series, and have no restrictions on
the datatype of output.

Most time series classification and regression algorithms use some form of
transformation into an alternative feature space. For example, we might extract some
summary time series features from each series, and fit a traditional classifier or
regressor on these features. For example, we could use
{py:class}`~aeon.transformations.collection.feature_based.Catch22`, which calculates 22 summary
statistics for each series.

```{code-block} python
from aeon.transformations.collection.feature_based import Catch22
import numpy as np

X = np.random.default_rng(42).random(size=(4, 1, 10))  # four cases of 10 timepoints
c22 = Catch22(replace_nans=True)  # transform to four cases of 22 features
print(c22.fit_transform(X).shape)
```

There are also series-to-series transformations, such as the
{py:class}`~aeon.transformations.collection.unequal_length.Padder` to lengthen
series and process unequal length collections.

```{code-block} python
from aeon.transformations.collection.unequal_length import Padder
from aeon.testing.data_generation import make_example_3d_numpy_list

X, _ = make_example_3d_numpy_list(  # unequal length data with 8-12 timepoints
    n_cases=2,
    min_n_timepoints=8,
    max_n_timepoints=12,
    random_state=0,
)
print(X[0])
print(X[1])
pad = Padder(padded_length=12, fill_value=0)  # pad to length 12
print(pad.fit_transform(X))
```

## Pipelines for aeon estimators

Like `scikit-learn`, `aeon` provides pipeline classes which can be used to chain
transformations and estimators together.

For machine learning tasks such as classification, regression and clustering, the
`scikit-learn` `make_pipeline` functionality can be used if the transformer outputs
a valid input type.

The following example uses the {py:class}`~aeon.transformations.collection.feature_based.Catch22`
feature extraction transformer and a random forest classifier to classify.

```{code-block} python
from aeon.datasets import load_italy_power_demand
from aeon.transformations.collection.feature_based import Catch22
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# Load the Italy Power Demand dataset
X_train, y_train = load_italy_power_demand(split="train")
X_test, y_test = load_italy_power_demand(split="test")

# Create and fit the pipeline
pipe = make_pipeline(
    Catch22(replace_nans=True),
    RandomForestClassifier(random_state=42),
)
pipe.fit(X_train, y_train)
# Make predictions like any other sklearn estimator
print(accuracy_score(y_test, pipe.predict(X_test)))
```

Like with pipelines, tasks such as classification, regression and clustering can use
the available `scikit-learn` functionality.

```{code-block} python
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, KFold
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.datasets import load_italy_power_demand

# Load the Italy Power Demand dataset
X_train, y_train = load_italy_power_demand(split="train")
X_test, y_test = load_italy_power_demand(split="test")

knn = KNeighborsTimeSeriesClassifier()
param_grid = {"n_neighbors": [1, 5], "distance": ["euclidean", "dtw"]}

gscv = GridSearchCV(knn, param_grid, cv=KFold(n_splits=4))
gscv.fit(X_train, y_train)

y_pred = gscv.predict(X_test)
print(y_pred[:6])
print(accuracy_score(y_test, y_pred))
print(gscv.best_params_)
```
