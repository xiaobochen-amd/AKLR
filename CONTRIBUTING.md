# Contributing to AKLR

## Code style and linting

We use [Ruff](https://docs.astral.sh/ruff/) for linting and formatting and [mypy](https://mypy-lang.org/)
for type checking. All checks run through [pre-commit](https://pre-commit.com/).

Set up once after cloning:

```bash
pip install -r requirements.txt
pre-commit install
```

After this, the hooks run automatically on every `git commit`. To check all files manually
(e.g. before opening a PR):

```bash
pre-commit run --all-files
```

You can also run the tools directly without pre-commit:

```bash
ruff check --fix .   # lint + auto-fix (import sorting, unused imports, ...)
ruff format .        # format code
mypy                 # type check aklr/
```

Ruff and mypy settings live in `pyproject.toml`; tool versions are pinned in `.pre-commit-config.yaml`
and `requirements.txt`.
