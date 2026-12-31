"""Labels PRs based on title and change list.

Must be run in a github action with the pull_request_target event. When a PR is
opened, labels are added based on the title and changed files. When the title of a PR
is edited, labels are updated based on the title only.

Based on the scikit-learn v1.3.1 label_title_regex.py script.
"""

import json
import os
import re
import sys

from _commons import informational_path_labels, section_labels, type_labels
from github import Github

context_dict = json.loads(os.getenv("CONTEXT_GITHUB"))

repo = context_dict["repository"]
g = Github(os.getenv("GITHUB_TOKEN"))
repo = g.get_repo(repo)
pr_number = context_dict["event"]["number"]
pr = repo.get_pull(number=pr_number)
labels = [label.name for label in pr.get_labels()]

if pr.user.login == "allcontributors[bot]":
    pr.add_to_labels("documentation", "no changelog")
    sys.exit(0)
elif "[bot]" in pr.user.login:
    sys.exit(0)


# title labels
def get_title_labels(title):
    """Get the type labels for the tags in a PR title.

    Tags are read from square brackets, e.g. "[ENH, DOC]", and from the first word of
    the title, so other uses of a tag word such as "Fix bug in X" are ignored.
    """
    first_word = re.match(r"\W*(\w*)", title).group(1)
    tag_text = " ".join(re.findall(r"\[([^\]]*)\]", title) + [first_word])
    tags = re.findall(r"[a-z]+", tag_text.lower())
    return [label for tag, label, _ in type_labels if tag.lower() in tags]


title_labels = get_title_labels(pr.title)
title_labels_to_add = list(set(title_labels) - set(labels))

if context_dict["event"]["action"] == "edited":
    # only remove labels for tags which were in the old title, labels without a tag
    # may have been added manually
    old_title_labels = get_title_labels(
        context_dict["event"]["changes"]["title"]["from"]
    )
    for label in set(old_title_labels) - set(title_labels):
        if label in labels:
            pr.remove_from_labels(label)

    if title_labels_to_add:
        pr.add_to_labels(*title_labels_to_add)
    sys.exit(0)

# content labels
paths = [file.filename for file in pr.get_files()]

package_labels = [(label, path) for label, _, path in section_labels if path]
present_package_labels = [label for label, _ in package_labels if label in labels]


def get_content_labels(label_paths):
    """Get the labels for paths which have changed files."""
    return [
        label
        for label, label_path in label_paths
        if any([label_path in path for path in paths])
    ]


content_package_labels = get_content_labels(package_labels)
content_labels = content_package_labels + get_content_labels(informational_path_labels)

content_labels_to_add = content_labels
content_labels_status = "used"
if len(present_package_labels) > 0:
    content_labels_to_add = []
    content_labels_status = "ignored"
if len(content_package_labels) > 3:
    content_labels_to_add = []
    content_labels_status = (
        "large" if content_labels_status != "ignored" else "ignored+large"
    )

# add to PR
if title_labels_to_add or content_labels_to_add:
    pr.add_to_labels(*title_labels_to_add + content_labels_to_add)

with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
    print(f"title-labels={json.dumps(title_labels)}", file=fh)  # noqa: T201
    print(f"title-labels-new={json.dumps(title_labels_to_add)}", file=fh)  # noqa: T201
    print(f"content-labels={json.dumps(content_labels)}", file=fh)  # noqa: T201
    print(f"content-labels-status={content_labels_status}", file=fh)  # noqa: T201
