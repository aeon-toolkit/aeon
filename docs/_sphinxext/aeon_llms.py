"""Write version-specific Markdown references for the HTML documentation."""

from pathlib import Path

import aeon
from aeon.base import BaseAeonEstimator
from aeon.utils.base import get_identifier
from aeon.utils.discovery import all_estimators

_STARTERS = {
    "Classification": "RocketClassifier",
    "Extrinsic regression": "KNeighborsTimeSeriesRegressor",
    "Clustering": "TimeSeriesKMeans",
    "Forecasting": "Theta",
    "Anomaly detection": "KMeansAD",
    "Segmentation": "ClaSPSegmenter",
    "Subsequence search": "MASS",
    "Whole series search": "NaiveSeriesSearch",
    "Feature extraction": "Catch22",
}
_CAPABILITIES = ("multivariate", "unequal_length", "missing_values")
_METHODS = (
    "fit",
    "predict",
    "predict_proba",
    "fit_predict",
    "transform",
    "fit_transform",
    "forecast",
    "iterative_forecast",
)

_GUIDE = """# aeon {version}

> Python toolkit for learning from time series. Check `aeon.__version__` before
> using these imports. This guide describes the package used to build these docs.

## Choose an input

- A collection is a NumPy array shaped `(n_cases, n_channels, n_timepoints)`.
  Keep the middle dimension for univariate cases. For unequal lengths, use
  a list of arrays shaped `(n_channels, n_timepoints)` with matching channels.
- For a classifier or extrinsic regressor, supply one label or continuous
  target per case. Call `model.fit(X_train, y_train).predict(X_test)`.
  Fit preprocessing on the training split only.
- A single series has shape `(n_timepoints,)` or `(n_channels, n_timepoints)`
  with time on the last axis. Check the estimator's axis setting. For MASS, fit on
  a collection and query with one window shaped `(n_channels, length)`.

## Starting points

| Task | Python import |
| --- | --- |
{imports}

## Load data

Import these functions from `aeon.datasets`. Named datasets may download files.

- `load_classification(name, split="train")` and `load_regression(name, split="train")`
  return `(X, y)`. Load the test split separately.
- `load_forecasting(name)` returns a data frame. Select the required series.
- `load_anomaly_detection((collection, dataset))` returns data and point labels.
  Check the time axis for multichannel inputs.
- For bundled examples, use `load_gunpoint()` for a collection and
  `load_airline()` for one series.

## Moving from sktime

- Use `from aeon.utils.discovery import all_estimators` and
  `all_estimators(type_filter="classifier")`. The sktime keyword is
  `estimator_types`. Filter by tags such as `capability:unequal_length`.
- For panel transformations use `aeon.transformations.collection` (singular).
  For one series use `aeon.transformations.series`.
- For point forecast errors use `sklearn.metrics.mean_absolute_error`.
  There is no `aeon.performance_metrics` package.
- For a non-seasonal Theta forecast, use `Theta().forecast(y)` for one step
  or `Theta().iterative_forecast(y, prediction_horizon=h)` for the next h steps.
  Check method support before translating sktime's `predict(fh=...)`.

## Documentation for this build

- [Choosing an estimator](estimator_selection.html)
- [Migrating from sktime](migration_from_sktime.html)
- [API reference](api_reference.html)
- [Full estimator registry](llms-full.txt)
"""

_REGISTRY = """
## Estimator registry

Each import names a class exported by this build. The task is its discovery
identifier. Rows marked scikit-learn use a tabular interface. The three flags
come from class tags, which can change with estimator parameters. A question
mark means the tag is absent. Check optional dependencies before construction.
The methods column lists common entry points.

| Public import | Task | Multivariate | Unequal length | Missing values | Methods |
| --- | --- | --- | --- | --- | --- |
"""


def _registry_row(path, cls):
    if issubclass(cls, BaseAeonEstimator):
        task = get_identifier(cls)
        tags = cls.get_class_tags()
    else:
        task = f"{path.split('.')[1]} (scikit-learn)"
        tags = {}
    flags = [
        {True: "yes", False: "no", None: "?"}[tags.get(f"capability:{key}")]
        for key in _CAPABILITIES
    ]
    methods = ", ".join(f"`{m}`" for m in _METHODS if hasattr(cls, m))
    module, _, name = path.rpartition(".")
    cells = [f"`from {module} import {name}`", task, *flags, methods]
    return "| " + " | ".join(cells) + " |"


def write_llms_txt(outdir, get_path):
    """Use the same public paths as the estimator overview, without fitting models."""
    # Different tasks can export classes with the same name (e.g. ROCKAD).
    paths = sorted((get_path(cls, name), cls) for name, cls in all_estimators())
    modules = {cls.__name__: path.rpartition(".")[0] for path, cls in paths}
    imports = []
    for task, name in _STARTERS.items():
        module = modules[name]
        imports.append(f"| {task} | `from {module} import {name}` |")
    guide = _GUIDE.format(version=aeon.__version__, imports="\n".join(imports))
    rows = [_registry_row(path, cls) for path, cls in paths]
    full = guide + _REGISTRY + "\n".join(rows) + "\n"
    # Prevent accidental inclusion of unbounded content such as full docstrings.
    if len(full.encode("utf-8")) > 100_000:
        raise ValueError("Condense the estimator registry before publishing it.")
    for filename, text in (("llms.txt", guide), ("llms-full.txt", full)):
        (Path(outdir) / filename).write_text(text, encoding="utf-8")
