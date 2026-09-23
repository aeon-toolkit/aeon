# AI usage policy

`aeon` accepts the use of AI tools (e.g. Copilot, Claude, Codex) as part of the
development process. What we do not accept are unsupervised contributions: issues,
pull requests and comments produced by AI tools or agents without a person who has
reviewed them, understands them and takes responsibility for them.

This policy covers everything submitted to the `aeon` GitHub repository, including
pull requests, issues, comments and reviews.

## Guidelines

- You are the responsible author of every line of code and every claim you submit,
however it was produced.
- Only submit AI-assisted code you understand and have tested. Explain your changes
in the pull request description in your own words.
- Familiarise yourself with the surrounding codebase and our contributor guidelines
before using AI tools. Without that context, AI output often misses repository
conventions, existing utilities and testing expectations.
- Disclose AI usage in the pull request template or issue form, stating which tools
you used and what for.
- AI tools and agents must not interact with the repository on their own. A person
must open issues and pull requests, claim issues, post comments and reply to
reviewers.
- AI tools can reproduce code from other projects. You are responsible for making
sure your contribution does not break copyright or licence terms.
- Keep communication clear and concise. If AI tools help you write, remove filler and
anything that is obvious from the changes themselves.

## Automated AI disclosure

Our [AGENTS.md](https://github.com/aeon-toolkit/aeon/blob/main/AGENTS.md) asks AI
agents to end anything they write for GitHub with a disclosure stating that it has
not been reviewed by a person, such as:

> This pull request includes code written with the assistance of AI.
> The code has **not yet been reviewed** by a human.

This automated disclosure is different from disclosing that you used AI tools, which
is expected and not penalised. For contributors without write access to the
repository, content that carries the automated disclosure is handled as follows:

- Pull requests and issues are labelled `unreviewed AI` and closed after 7 days.
- Pull requests linked to a `good first issue` are closed immediately.
- Comments are hidden as off-topic.
- Requests to the `@aeon-actions-bot` assignment bot are refused.

To keep a pull request or issue open, review it yourself, then replace the automated
disclosure with your own. Removing the automated disclosure states that you have
reviewed the content and take responsibility for it. Removing it without doing so
breaks this policy.

## Enforcement

Maintainer time is limited. We may close pull requests and issues that break this
policy without review, and block accounts that repeatedly do so.
