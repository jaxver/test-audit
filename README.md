# test-audit

[![CI](https://github.com/jaxver/test-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/jaxver/test-audit/actions/workflows/ci.yml)

Part of [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack).

A local static checker for fast structural sanity checks on tests. It looks for a
few code shapes, such as an assertion that is always true. It is not a general
detector of weak or wrong tests, and it misses most of them. It never reads test
names, comments or formatting, and neither imports nor runs the tests it scans.
It currently checks Python test files.

## Run from a checkout

Build the Rust binary (Rust toolchain required; Git for tracked-file discovery):

```sh
cargo build --release
./target/release/test-audit --root /path/to/project
./target/release/test-audit --root /path/to/project --json
```

Or build/install a wheel with `pip install .` (maturin, `bin` bindings) and use
the `test-audit` command. The Python reference remains runnable with
`python testaudit.py --root /path/to/project` (Python 3.11+, no runtime
dependencies). The default root is the current directory. Paths after the
flags limit a scan to specific files relative to the root.

Additional modes: `--dump-pairs [--repo-id ID]` emits one JSONL record per
Python/C# test; `--model-endpoint URL [--model-threshold P]` asks a scoring
endpoint for extra, audit-only findings (see below). Conformance is checked with
`python conformance/run.py -- "$PWD/target/release/test-audit"`.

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

## Optional model triage (experimental, opt-in, audit only)

`--model-endpoint URL` is an experimental, opt-in reading aid and never a CI
blocker for the shipped model. It posts dumped records to `/v1/score`
(`{"records": [...]}`) and reads back `results` with `file_path`, `test_id`,
`defect_probability`, `category` and `tier`. `tier` is `audit`, `ok` or
`block`. `--check` prints `audit` findings as `WARN ... [model-audit]` and
keeps exit code 0; only a `block` tier fails the check (exit 1), which the
shipped model never emits. Endpoint failures (connection, timeout, malformed
response, unknown tier, missing field) exit 2. Report mode lists non-`ok`
findings as `model-defect` (`--model-threshold P` adds a probability floor,
default 0; `--json` shows `category: model-audit`).

`--model-endpoint` works with `--check` and report mode, not with
`--update-baseline` or `--dump-pairs`.

Measured on the locked 614-test holdout (74 defects), the shipped 137M model
(CodeRankEmbed + XGBoost, trained on 2,363 Python/C#/TypeScript/Rust tests) is
weak: PR-AUC 0.217 (95% CI 0.138-0.335, prevalence 0.121), and at its frozen
audit threshold it flags 12 tests with 2 true defects: precision 16.7%, recall
2.7% (10 false positives). The static rules alone flag 8 tests with 4 true
defects: precision 50.0%, recall 5.4%. The model adds one true defect and nine
false positives on top of the rules. Treat model findings as triage hints to
read, never as proof, and never as a blocker.

`--json` prints findings as a JSON list of `path`, `test`, `line`, `rule`,
`hint` and `category`.

## Scope and limits

- Rules are heuristic. Assertion helpers the scanner cannot resolve can produce
  false positives.
- Scan a trusted checkout. The checker reads source files on disk, does not
  modify tests and uploads nothing, unless you pass `--model-endpoint`: that
  sends test and production code for scanned tests to the URL you give. The
  shipped model's holdout precision is 16.7% at 2.7% recall; it is a reading aid
  only.

`tools/mutation_evidence.py` is a separate offline helper that reads mutation
reports. The CLI does not use it.

Run the scanner's synthetic regression tests with `python -m pytest`.

## Related

- [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack)
- [spec-kit-evidence](https://github.com/jaxver/spec-kit-evidence)
- [agent-guardrails](https://github.com/jaxver/agent-guardrails)

MIT. See [LICENSE](LICENSE).