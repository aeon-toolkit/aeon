"""Write version-specific Markdown references for the HTML documentation."""

import re
from pathlib import Path

from sphinx.util import logging

import aeon
from aeon.base import BaseAeonEstimator
from aeon.utils.base import get_identifier
from aeon.utils.discovery import all_estimators

_LOGGER = logging.getLogger(__name__)

_STARTERS = {
    "Classification": "RocketClassifier",
    "Extrinsic regression": "KNeighborsTimeSeriesRegressor",
    "Clustering": "TimeSeriesKMeans",
    "Forecasting": "ETS",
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

# llms.txt parsers only keep links from level two sections, so the guidance before
# the documentation links uses bold labels instead of headings.
_GUIDE = """# aeon {version}

> Python toolkit for learning from time series. Check `aeon.__version__` before
> using these imports. This guide describes the package used to build these docs.

**Choose an input**

- A collection is a NumPy array shaped `(n_cases, n_channels, n_timepoints)`.
  Keep the middle dimension for univariate cases. For unequal lengths, use
  a list of arrays shaped `(n_channels, n_timepoints)` with matching channels.
- For a classifier or extrinsic regressor, supply one label or continuous
  target per case. Call `model.fit(X_train, y_train).predict(X_test)`.
  Fit preprocessing on the training split only.
- A single series has shape `(n_timepoints,)` or `(n_channels, n_timepoints)`
  with time on the last axis. Check the estimator's axis setting. For MASS, fit on
  a collection and query with one window shaped `(n_channels, length)`.

**Starting points**

| Task | Python import |
| --- | --- |
{imports}

Some estimators need packages that `pip install aeon` does not include. The
Requires column of the [registry](llms-full.txt) names them. Most are installed by
`pip install "aeon[all_extras]"`. TensorFlow estimators need Python 3.13 or lower.

**Load data**

Import these functions from `aeon.datasets`. Named datasets may download files.

- `load_classification(name, split="train")` and `load_regression(name, split="train")`
  return `(X, y)`. Load the test split separately.
- `load_forecasting(name)` returns a data frame. Select the required series.
- `load_anomaly_detection((collection, dataset))` returns data and point labels.
  Multivariate data has shape `(n_timepoints, n_channels)`. Pass `axis=0` when
  giving it to a series anomaly detector, as in `KMeansAD().fit_predict(X, axis=0)`.
- For bundled examples, use `load_gunpoint()` for a collection and
  `load_airline()` for one series.

## Documentation for this build

- [Choosing an estimator](estimator_selection.md)
- [API reference, HTML](api_reference.html)
- [Full estimator registry](llms-full.txt)
"""

_REGISTRY = """
## Estimator registry

Each import names a class exported by this build. The task is its discovery
identifier. Rows marked scikit-learn use a tabular interface. The three flags
come from class tags, which can change with estimator parameters. A question
mark means the tag is absent. Requires lists the optional packages an estimator
needs, and is blank if there are none. The methods column lists common entry points.

| Public import | Task | Multivariate | Unequal length | Missing | Requires | Methods |
| --- | --- | --- | --- | --- | --- | --- |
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
    requires = tags.get("python_dependencies") or []
    if isinstance(requires, str):
        requires = [requires]
    requires = ", ".join(f"`{r}`" for r in requires)
    methods = ", ".join(f"`{m}`" for m in _METHODS if hasattr(cls, m))
    module, _, name = path.rpartition(".")
    cells = [f"`from {module} import {name}`", task, *flags, requires, methods]
    return "| " + " | ".join(cells) + " |"


def write_llms_txt(srcdir, outdir, get_path):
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
    # Flag accidental inclusion of unbounded content such as full docstrings.
    if len(full.encode("utf-8")) > 100_000:
        _LOGGER.warning("llms-full.txt exceeds 100 KB, condense the registry.")
    for filename, text in (("llms.txt", guide), ("llms-full.txt", full)):
        (Path(outdir) / filename).write_text(text, encoding="utf-8")
    # Publish the guide as Markdown. Pages it links to are only built as HTML.
    page = (Path(srcdir) / "estimator_selection.md").read_text(encoding="utf-8")
    page = re.sub(r"\]\(([\w/]+)\.md\)", r"](\1.html)", page)
    (Path(outdir) / "estimator_selection.md").write_text(page, encoding="utf-8")
