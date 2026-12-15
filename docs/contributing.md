# Contributing to aeon

`aeon` is a community-driven project and contributions are most welcome. We value all
kinds of contributions, not just code. Improvements to docs, bug reports, and taking
on communications or code of conduct responsibilities are all examples of valuable
contributions beyond code which help make `aeon` a great package.

`aeon` is maintained by volunteers with limited time. The rules on this page keep
reviewing manageable, and contributions which do not follow them are closed, in most
cases automatically. The rules on claiming issues, linking pull requests and the
automated AI disclosure apply to contributors without write access to the repository.

## Before you start

Please consider whether you will be able to tackle an issue or pull request (PR) before
assigning yourself to it. If the issue requires editing Python code, you should have
some experience with Python and be able to run tests. If the issue tackles the
specifics of a machine learning algorithm, some relevant knowledge of machine learning
will be required. While we want to encourage new contributors, a base level
of knowledge is required to make a meaningful contribution to certain issues.
AI tools are not a replacement for this knowledge.

AI tools are welcome, but you are responsible for everything you submit. Read our
[AI usage policy](contributing/ai_policy.md) before using them to contribute.

When implementing new algorithms, developers may require some benchmarking
against alternative implementations or published results. This is likely to
be the case for complex published algorithms which are not contributed by trusted
developers or the original authors. A developer may eventually do this themselves if the
contributor is unable to, but this is a time-consuming process and may delay the
merging of the PR significantly. Please be aware of this when assigning
yourself to an issue for such algorithms.

When using code from another package or writing code inspired from another implementation,
please mention this in your PR. At the very least credit must be given where
applicable. If the package has a different license, using the code as is may not be
acceptable. Using others code without credit will likely result in your PR being closed.

## Contributing step by step

Making contributions to open-source projects takes a bit of proactivity and can be
daunting at first, but members of the community are here to help and answer questions.
If you get stuck, please don’t hesitate to talk with us or raise an issue.

Recommended steps for first time contributors, or to get started with regular
contributions:

1. Say hello in the `introductions` or `contributors` channel on [Discord](https://discord.gg/D6rzqHGKRJ)
and mention which places you are interested in contributing to.
2. Get set up for development, see the [developer install instructions](developer_guide/dev_installation.md)
for creating a fork of `aeon`.
3. Pick an `enhancement`, `documentation` or `maintenance` issue from the [issue list](https://github.com/aeon-toolkit/aeon/issues)
to complete i.e. improving an algorithm, docstring or test. The [good first issue](https://github.com/aeon-toolkit/aeon/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22)
list may be a good place to start. Issues labelled `needs discussion` are not open for
contributions until a maintainer removes the label.
4. Claim the issue you want to work on, so that others know you are working on it.
**First ensure that the issue is not already being worked on. Check its assignees,
look for linked PRs and search the issue number in the pull requests list.** Then
post a comment on the issue:

    ```
    @aeon-actions-bot assign me
    ```

    - You can hold up to three issues at a time. Posting the same comment again
    unassigns you.
    - Do not claim an issue someone else holds. If it is a larger issue with multiple
    components, ask a maintainer to assign you and indicate which part you are working
    on.
    - If you have not opened a PR linked to the issue within 7 days of claiming it, you
    will be unassigned so that others can pick it up. If the work will take longer,
    ask a maintainer to assign you instead.
    - Please ensure you understand and have a plan for resolving the issue before
    claiming it. Feel free to ask for clarification if you are unsure. A Core
    Developer may suggest a different issue if the one you chose is complex or
    somebody is already working on it.
5. Create a [pull request (PR)](https://github.com/aeon-toolkit/aeon/compare)
with your changes from your fork. For help, see the [GitHub documentation](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-a-fork)
or ask in [Discord](https://discord.gg/D6rzqHGKRJ).
    - Link the issue in the PR description with a keyword, i.e. `Fixes #1234`. PRs from
    contributors without write access which do not link an issue assigned to their
    author are closed.
    - Follow the PR template, template comments and checklist, including the AI
    disclosure section. **Do not just delete the PR template text.**
    - Start the title with an appropriate [title tag](contributing/issues.md).
    - You can have up to three open PRs at a time, not counting drafts.
6. PRs from contributors without write access are first reviewed by
[CodeRabbit](https://www.coderabbit.ai/), an AI code review tool we are trialling.
Maintainers usually review a PR once its comments have been addressed, either by
fixing the problem or by replying to explain why it does not apply. The tool can be
wrong, so you do not have to accept every suggestion, but replies must be written by
you. A Core Developer will then review your PR and may provide feedback, which you can
then address. If you are unsure about any feedback, please ask for clarification. Please
be patient, as Core Developers are volunteers and may be busy with other tasks or life
outside the package. It could take a while to get a review during
slow periods, so please do not rush to @ developers or repeatedly ask for a review.
Consider opening the PR as a draft until it is ready for review and passing tests.
Draft PRs are not reviewed. Drafts with no activity from their author for 7 days get
a warning comment and are closed 7 days later.
7. Respond to reviews if applicable. If you disagree with a change, discuss with the reviewer.
Push code as required. Please avoid force-pushing code unless necessary, as this can make
reviewing more difficult and interacts poorly with some CI elements.
8. Once your PR is approved, it will be merged into the `aeon` repository. Thanks for
making a contribution! Make sure you are included in the [list of contributors](contributors.md).

Further guidance for contributing to `aeon` via GitHub can be found on the
[developer guide](developer_guide.md). It is not necessary to read everything here prior to
contributing, but if your issue is related to a specific topic i.e. documentation or
testing you may find it useful.

If your intended method of contribution does not fit into the above steps, please
reach out to us on [Discord](https://discord.gg/D6rzqHGKRJ)
for discussion. While GitHub contributions are the most common, it is not the only
way to contribute to `aeon`.

## Why was my pull request closed?

Pull requests and issues are closed, often automatically, for the reasons below. Where
there is a delay, you are warned first with a comment or the `unreviewed AI` label, and
the item is closed 7 days later unless the problem is fixed. Maintainers can also
remove the label to stop the closure.

Once you have fixed the problem, you can reopen your PR. If the reopen button is
missing, which happens when the branch was force-pushed after the PR was closed, open
a new PR from the same branch. Issues cannot be reopened by their author after
someone else has closed them, so comment on the issue or talk to us on
[Discord](https://discord.gg/D6rzqHGKRJ) instead.

### No issue assigned to you

The PR does not link an issue assigned to you. Claim the issue as described in step 4,
then reopen the PR. If there is no issue for your change, open one first. Issues
labelled `needs discussion` cannot be claimed until a maintainer removes the label.

### Issue already claimed

The PR links an issue which is assigned to someone else. Only one contributor works on
an issue at a time. You can ask on the issue or on Discord whether it is still being
worked on. Claims are released after 7 days if no PR has been opened, after which you
can claim the issue and reopen your PR.

### Unreviewed AI output

The PR or issue carried the automated AI disclosure from our
[AGENTS.md](https://github.com/aeon-toolkit/aeon/blob/main/AGENTS.md), so it was
labelled `unreviewed AI` and closed 7 days later. To keep it open, review the content
yourself and replace the automated disclosure with your own. See the
[AI usage policy](contributing/ai_policy.md).

### Good first issue with unreviewed AI output

Good first issues are for people learning the `aeon` codebase. PRs linked to them
which carry the automated AI disclosure are closed immediately.

### Inactive pull request

The draft PR had no activity from its author for 7 days, so it got a warning comment
and was closed 7 days later. Pushing a commit or commenting after the warning keeps it
open. Reopen the PR when you resume work.

### Other reasons

Maintainers may also close PRs which duplicate another open PR, disregard the PR
template, do not attempt to resolve the linked issue or break the
[AI usage policy](contributing/ai_policy.md).

### Hidden comments

Comments carrying the automated AI disclosure are hidden as off-topic, and requests to
`@aeon-actions-bot` carrying it are refused. Comments and claims must be made by a
person.

## Acknowledging Contributions

We follow the [all-contributors specification](https://allcontributors.org) and
recognise various types of contributions. Take a look at our past and current
[contributors](contributors.md)!

If you are a new contributor, make sure we add you to our list of contributors. All
contributions are recorded in [.all-contributorsrc](https://github.com/aeon-toolkit/aeon/blob/main/.all-contributorsrc).
Alternatively, you can use the [@all-contributors](https://allcontributors.org/docs/en/bot/usage)
bot to do this for you. If the contribution is contained in a PR, please only @ the bot
when the PR has been merged. A list of relevant tags can be found [here](https://allcontributors.org/en/reference/emoji-key/).

## Joining `aeon` as a Core Developer

`aeon` Core Developers have write access to the repository and the ability to vote on
community decisions. For more details on this role, please refer to the
[about](about.md) and [governance](governance.md) pages.

If you would like to become a Core Developer, the best way is to reach out and express
your interest. We are particularly open to dedicated contributors who have made
high-quality contributions to the project, as well as time series researchers and
industry professionals.

## Further Reading

For further information on contributing to `aeon`, please see the following pages.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card}
:text-align: center

Developer Guide

^^^

Guidance for `aeon` developers on a range of topics.

+++

```{button-ref} developer_guide
:color: primary
:click-parent:
:expand:

Developer Guide
```

:::

:::{grid-item-card}
:text-align: center

Opening Issues

^^^

Guidance for issues and reporting bugs in `aeon`.

+++

```{button-ref} contributing/issues
:color: primary
:click-parent:
:expand:

Opening Issues
```

:::

:::{grid-item-card}
:text-align: center

AI Usage Policy

^^^

How AI tools can and cannot be used to contribute to `aeon`.

+++

```{button-ref} contributing/ai_policy
:color: primary
:click-parent:
:expand:

AI Usage Policy
```

:::

:::{grid-item-card}
:text-align: center

Mentoring and Projects

^^^

`aeon` projects and mentoring opportunities.

+++

```{button-ref} projects
:color: primary
:click-parent:
:expand:

Mentoring and Projects
```
:::

::::

```{toctree}
:hidden:

contributing/issues.md
contributing/ai_policy.md
```
