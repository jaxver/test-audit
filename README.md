# test-audit

[![CI](https://github.com/jaxver/test-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/jaxver/test-audit/actions/workflows/ci.yml)

Part of [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack).

A local static checker that flags tests which cannot catch a bug. It keeps a small
set of rules it can be precise about, never reads test names, comments or
formatting, and neither imports nor runs the tests it scans. It currently checks
Python test files.

## Run from a checkout

Requires Python 3.11 or later and Git for tracked-file discovery. No Python
runtime dependencies.

```sh
python /path/to/test-audit/testaudit.py --root /path/to/project
python /path/to/test-audit/testaudit.py --root /path/to/project --json
```

Or install locally with `pip install /path/to/test-audit` and use the
`test-audit` command. The default root is the current directory. Paths after
the flags can limit a scan to specific files relative to the root.

## Rules

Blocking under `--check`:

- `py-cannot-fail`: an assertion that is true whatever the code does
  (`len(x) >= 0`, `x or True`, `isinstance(x, type(x))`, `assert True`).
- `py-source-grep`: the test reads source text and only probes it.
- `py-xfail-non-strict`: an xfail that passes whether or not the bug is fixed.

Reported, never blocking:

- `py-no-assert`: nothing can fail the test.
- `py-weak-only`: every assertion is a non-null, type or non-empty check.

A test can be weak in ways these rules cannot see. A clean run is not evidence
that a test suite is good.

## Optional baseline

Default mode only reports; findings don't change the exit status. To stop
blocking findings from growing without requiring a cleanup first:

```sh
test-audit --update-baseline --allow-new
test-audit --check
```

Review and commit the baseline in the project being scanned. It defaults to
`.test-audit-baseline.json`; `--baseline PATH` overrides it. The check fails
when a per-file, per-rule count increases. It also asks you to record reductions
with `--update-baseline`. Counts do not track individual tests. Exit codes: 0
success, 1 baseline violation, 2 tool error (including an unreadable file).

`--json` prints findings as a JSON list of `path`, `test`, `line`, `rule`,
`hint` and `category`.

## Scope and limits

- Rules are heuristic. Assertion helpers the scanner cannot resolve can produce
  false positives.
- Scan a trusted checkout. The checker reads source files on disk and does not
  upload them. It does not modify tests.

`tools/mutation_evidence.py` is a separate offline helper that reads mutation
reports. The CLI does not use it.

Run the scanner's synthetic regression tests with `python -m pytest`.

## Related

- [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack)
- [spec-kit-evidence](https://github.com/jaxver/spec-kit-evidence)
- [agent-guardrails](https://github.com/jaxver/agent-guardrails)

MIT. See [LICENSE](LICENSE).