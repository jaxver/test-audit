# Contributing

## Setup

Requires Python 3.11 or later and Git.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e ".[test]" ruff
```

## Checks

Run the test suite and linter before opening a pull request:

```sh
pytest
ruff check testaudit.py tools tests conformance
python -m unittest discover -s ml/mining/tests
python -m unittest discover -s ml/v2/tests
python -m unittest discover -s ml/v3/tests
python -m unittest discover -s ml/v32/tests
cargo test
cargo test --features neural
cargo clippy --all-targets -- -D warnings
```

## Pull Requests

- Keep changes focused and include synthetic regression tests for new rules,
  evidence parsers, or bug fixes.
- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
  messages (for example, `feat: ...`, `fix: ...`, `chore: ...`).
- Never commit private repositories, absolute user paths, or generated scan
  outputs.
- Ensure CI passes on Python 3.11 and 3.12 and that license metadata stays
  REUSE-compliant.
