# test-audit

[![CI](https://github.com/jaxver/test-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/jaxver/test-audit/actions/workflows/ci.yml)

Part of [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack).

A local static checker for Python and C# tests. It points to tests worth reviewing:
missing assertions, mock-only checks, assertions that restate the code, and other
patterns that can hide regressions. Findings are review prompts, not instructions
to remove tests. The checker neither imports nor runs the tests it scans.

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

## Optional baseline

Default mode only reports; findings don't change the exit status. To prevent
existing findings from growing without requiring a cleanup first:

```sh
test-audit --update-baseline --allow-new
test-audit --check
```

Review and commit the baseline in the project being scanned. It defaults to
`.test-audit-baseline.json`; `--baseline PATH` overrides it. The check fails
when a per-file, per-rule count increases. It also asks you to record reductions
with `--update-baseline`. Counts do not track individual tests: trading one
finding for another in the same file and rule can pass. Advisory rules never
affect the baseline. Exit codes: 0 success, 1 baseline violation, 2 tool error.

## Advisory review & offline evidence

Report mode also emits non-blocking advisory findings (`category`, optional
`related_test` for subsumed overlap, and assertion-level `line` numbers for
weak assertions or spy checks):

- `no-outcome`: assertion that cannot fail, echo, forwarding spy, fixture-only,
  constant loop, or UI existence-only checks.
- `weak-assertion`: weak/unpaired assertions or read-only call-count checks.
- `overlap`: conservatively subsumed sibling tests (`related_test` names the
  covering test).
- `property-candidate`: example-based tests that map directly to invariants,
  reference oracles, scalar grammars, or backend-toggle properties.
- `mock-hygiene` / `timing`: broad internal patching or unbounded timing checks.

Optionally attach offline mutation evidence without changing blocking exit
behavior (`--evidence` supports `test-audit-evidence/1`, [fermut](https://pypi.org/project/fermut/), [Stryker.NET](https://github.com/stryker-mutator/stryker-net),
and [cargo-mutants](https://github.com/sourcefrog/cargo-mutants) reports; `--run-mutations` runs a small allowlisted set of
Python AST mutations in an isolated temp copy):

```sh
test-audit --root /path/to/project --evidence report.json --json
test-audit --root /path/to/project --run-mutations --mutate-target pkg/core.py --json
```

Evidence distinguishes `unique-kill`, `kills`, `selected-no-kill`, `not-run`, and
`unmapped`/`unknown` (`unique-kill` is only reported when the backend records all
killing tests).

## Scope and limits

- Python rules use an AST. C# rules use a lexer and a limited same-project
  helper lookup, not compiler semantics.
- Checks are heuristic. They don't prove whether a test catches a regression,
  and assertion helpers the scanner cannot resolve can produce false positives.
- Scan a trusted checkout. The checker reads source files on disk and does not
  upload them. It does not modify tests.

Run the scanner's synthetic regression tests with `python -m pytest`.

## Related

- [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack)
- [spec-kit-evidence](https://github.com/jaxver/spec-kit-evidence)
- [agent-guardrails](https://github.com/jaxver/agent-guardrails)

MIT. See [LICENSE](LICENSE).
