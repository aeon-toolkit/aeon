"""Labels shared by the pull request labeler, welcome comment and changelog generator.

Labels other than the type and section labels below, e.g. "examples" or "deep
learning", are informational. They describe a pull request but do not affect where it
goes in the changelog. The "no changelog" label leaves a pull request out of the
changelog entirely.
"""

# Type labels, added by the labeler when the pull request title includes the tag, e.g.
# "[ENH] Add a new classifier". The changelog groups entries in each section by type.
# If you edit these, consider editing the PR template as well.
type_labels = [
    ("ENH", "enhancement", "Enhancements"),
    ("MNT", "maintenance", "Maintenance"),
    ("BUG", "bug", "Bug Fixes"),
    ("DOC", "documentation", "Documentation"),
    ("REF", "refactor", "Refactored"),
    ("DEP", "deprecation", "Deprecation"),
    ("GOV", "governance", "Governance"),
]

# Section labels. The changelog lists a pull request under the section for each of
# these labels it has, or under "Other" if it has none. Package labels are added by the
# labeler when the pull request changes files under their path.
section_labels = [
    ("anomaly detection", "Anomaly Detection", "aeon/anomaly_detection/"),
    ("base", "Base", "aeon/base/"),
    ("benchmarking", "Benchmarking", "aeon/benchmarking/"),
    ("classification", "Classification", "aeon/classification/"),
    ("clustering", "Clustering", "aeon/clustering/"),
    ("datasets", "Datasets", "aeon/datasets/"),
    ("dependencies", "Dependencies", None),
    ("distances", "Distances", "aeon/distances/"),
    ("forecasting", "Forecasting", "aeon/forecasting/"),
    ("networks", "Networks", "aeon/networks/"),
    ("regression", "Regression", "aeon/regression/"),
    ("segmentation", "Segmentation", "aeon/segmentation/"),
    ("similarity search", "Similarity Search", "aeon/similarity_search/"),
    ("testing", "Unit Testing", "aeon/testing/"),
    ("transformations", "Transformations", "aeon/transformations/"),
    ("utils", "Utilities", "aeon/utils/"),
    ("visualisation", "Visualisations", "aeon/visualisation/"),
]

# Informational labels added by the labeler when the pull request changes files under
# their path. These do not count towards the package limit for automatic labelling.
informational_path_labels = [
    ("examples", "examples/"),
]

# CI control labels, toggled by the checkboxes in the pull request welcome comment
label_options = [
    ("full pre-commit", "Run `pre-commit` checks for all files"),
    ("run typecheck test", "Run `mypy` typecheck tests"),
    ("full pytest actions", "Run all `pytest` tests and configurations"),
    ("full examples run", "Run all notebook example tests"),
    ("codecov actions", "Run numba-disabled `codecov` tests"),
    ("no numba cache", "Disable numba cache loading"),
]
