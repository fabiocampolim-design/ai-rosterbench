# Contributing to AI RosterBench

Start with a decision someone needs to make. For a new suite, show a
synthetic task, an independently checked answer, the scoring rule and
a credible failure case. Explain what the result can establish.

## Local development

Use a fresh Linux checkout, Python 3.14 and uv. Dependency installation
can require network access. The following checks require no provider account.

```sh
uv sync --locked --all-extras
.venv/bin/ruff check ai_rosterbench aieval tests setup.py
.venv/bin/ruff format --check ai_rosterbench aieval tests setup.py
.venv/bin/python -m pytest -q
.venv/bin/rosterbench plan examples/factors.toml -q
```

For a CLI change, check JSON on stdout and progress on stderr. For a
grader change, include pass, fail and missing-output cases. For a connector
change, use a simulated transport and cover refusals and interrupted calls.

## Before sending a pull request

- Keep the change focused. Explain how it affects existing runs and scores.
- Check your author and committer identity before creating public commits.
  Use a private or no-reply address if needed.
- Keep logs, transcripts, account details and datasets out of patches.
  Document licensing and attribution for new dependencies or examples.
- Update the guide and [changelog](CHANGELOG.md) for user-visible changes.

Please follow the [community standards](CODE_OF_CONDUCT.md). Use the
[private reporting guide](SECURITY.md) for sensitive issues.

The default standalone suite excludes integration cases that require
separately fetched datasets. It uses local fixtures and blocks external
connections and keyring access in ordinary tests. A Linux-only loopback
test can skip when the required user scope or isolation tools are missing.
Use the locked environment for comparisons. The recorded lock digest
identifies the reference lock file. Check the recorded installed package
versions separately when using pip.
