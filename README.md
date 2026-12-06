# test-smells

A local static checker for Python and C# tests. It points to tests worth reviewing:
missing assertions, mock-only checks, assertions that restate the code, and other
patterns that can hide regressions. Findings are review prompts, not instructions
to remove tests. The checker neither imports nor runs the tests it scans.

## Run from a checkout

Requires Python 3.11 or later and Git for tracked-file discovery. No Python
runtime dependencies.

```sh
python /path/to/test-smells/smellcheck.py --root /path/to/project
python /path/to/test-smells/smellcheck.py --root /path/to/project --json
```

Or install locally with `pip install /path/to/test-smells` and use the
`test-smells` command. The default root is the current directory. Paths after
the flags can limit a scan to specific files relative to the root.

## Optional baseline

Default mode only reports; findings don't change the exit status. To prevent
existing findings from growing without requiring a cleanup first:

```sh
test-smells --update-baseline --allow-new
test-smells --check
```

Review and commit the baseline in the project being scanned. It defaults to
`.test-smells-baseline.json`; `--baseline PATH` overrides it. The check fails
when a per-file, per-rule count increases. It also asks you to record reductions
with `--update-baseline`. Counts do not track individual tests: trading one
finding for another in the same file and rule can pass. Advisory rules never
affect the baseline. Exit codes: 0 success, 1 baseline violation, 2 tool error.

## Scope and limits

- Python rules use an AST. C# rules use a lexer and a limited same-project
  helper lookup, not compiler semantics.
- Checks are heuristic. They don't prove whether a test catches a regression,
  and assertion helpers the scanner cannot resolve can produce false positives.
- Scan a trusted checkout. The checker reads source files on disk and does not
  upload them. It does not modify tests.

Run the scanner's synthetic regression tests with `python -m pytest`.

MIT. See [LICENSE](LICENSE).
