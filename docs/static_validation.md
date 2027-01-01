# Static Validation & Git Hooks

`test-audit` runs an offline, zero-dependency static validation suite across Python, Rust, packaged model bundles, conformance fixtures, and CI workflows. Every validator uses Python 3.11+ standard library only, fails closed if it scans zero files, and returns exit `0` (pass), `1` (violation or stale baseline), or `2` (tool error).

## Quick Setup

Install the `pre-commit`, `pre-push`, and `commit-msg` hooks with `prek` (or `pre-commit`):

```sh
prek install --allow-missing-config -t pre-commit -t pre-push -t commit-msg
```

Run stages manually at any time:

```sh
prek run --all-files
prek run --hook-stage pre-push --all-files
```

## Historical Bug Taxonomy Covered Statically

Each rule encodes a defect class previously fixed in this repository's history.

| Historical bug class | Reference commits | Static check / hook | Stage |
|---|---|---|---|
| Missing imports (`defaultdict`), duplicate dict keys (`F601`), unchained `raise` (`B904`), ruff findings in `ml/` & core | `b9d92cf`, `506561f`, `6e6c7eb` | `ruff-core` + `ruff-ml-correctness` (`ruff-ml.toml`) + `py-guarded-noqa` | `pre-commit`, CI |
| AST cache keyed on `id(node)` returning stale hits after GC | `b8c1afc`, `46010bb` | `python-invariants` (`py-id-cache-key`) | `pre-commit`, CI |
| Unreadable source file silently skipped instead of exit 2 | `9848ff3`, `bfce4cd` | `python-invariants` (`py-silent-io-skip`), `rust-invariants` (`rs-silent-read-skip`) | `pre-commit`, CI |
| Swallowed broad exceptions (`except Exception: pass/continue`) | `9848ff3`, `506561f` | `python-invariants` (`py-swallowed-error` shrink-only ratchet) | `pre-commit`, CI |
| Missing subprocess timeouts hanging mining/verify runs | `1258019`, `b72390b`, `a366bd1` | `python-invariants` (`py-subprocess-timeout` shrink-only ratchet) | `pre-commit`, CI |
| Unguarded FP16 CUDA autocast overflow during student training | `5d4327a` | `python-invariants` (`py-torch-fp16-train-autocast`) | `pre-commit`, CI |
| Rust byte-offset `&str` slicing panicking on UTF-8 boundaries | `f4a8e06` | `rust-invariants` (`rs-unsafe-str-slice`) | `pre-commit`, CI |
| `O(N^2)` newline byte-rescanning in tree-sitter AST walkers | `51df3ba` | `rust-invariants` (`rs-line-index-rescan`) | `pre-commit`, CI |
| Reading raw `args.model_bundle` (`"auto"`) instead of resolved bundle path | `e0f9ade` | `rust-invariants` (`rs-raw-model-bundle-alias`) | `pre-commit`, CI |
| Stack overflow on cyclic variable references in field slice walker | `99cf11d` | `rust-invariants` (`rs-cycle-guard-missing`) | `pre-commit`, CI |
| Hardcoded `/tmp/` defaults, local home paths, or credentials | `848ab7d` | `oss-hygiene` (`oss-local-path`, `oss-tmp-default`, `oss-secret`, optional local denylist) | `pre-commit`, `pre-push`, CI |
| Conformance fixture drift or gitignored fixture omitted from fresh clones | `2545d87`, `6d69038`, `ec32163` | `repo-contracts` (`conformance-sha256` + `git ls-files` check) | `pre-commit`, CI |
| Model bundle feature-name drift, out-of-bounds splits, `NaN`/Inf, unguarded v3.2 `tau_block < 1.0`, inverted cascade cutoffs | `d5063c2`, `094f841`, `ae42841`, `656da03` | `repo-contracts` (`model-bundle-schema`) | `pre-commit`, CI |
| Python reference vs Rust rule table drift or manifest version mismatch | `bfce4cd`, `ae42841` | `repo-contracts` (`rule-parity`, `package-metadata`) | `pre-commit`, CI |
| Silent CI gate bypasses (`|| true`, `continue-on-error`, `if: always()`, single-star `paths:`, missing `pipefail`, floating `@main`) | `2ee33a5` | `workflow-gates` | `pre-commit`, CI |
| Weakened test assertions, deleted assertions, or raised timeouts | `094f841`, `12076c7` | `assert-weakening` (`W1`, `W2`, `W3`) | `pre-push` |
| Bug-fix commits shipping without a regression test | repo-wide | `fix-has-test` (recognizes `tests/`, `conformance/`, and inline Rust `#[test]`) | `pre-push` |
| Non-conventional commit subjects | repo-wide | `conventional-commit-subject` | `commit-msg` |
| Rust lint/type/struct regressions & unit/conformance drift | `c5cdfb5`, `ec32163`, `93e4aca` | `cargo-clippy`, `cargo-test-lib`, `python-unit-and-conformance` | `pre-push`, CI |

Semantic and domain-logic fixes (such as AST matcher edge cases, taint propagation heuristics, mutation operator scoping, and ML calibration joins) cannot be proved purely statically without high false positives; those remain enforced by unit tests, `conformance/run.py`, and the `fix-has-test` and `assert-weakening` pre-push gates.

## Shrink-Only Baselines & Exemptions

Ratcheted checks store legacy counts in `tools/validators/python_invariants_baseline.json` and `tools/validators/oss_hygiene_baseline.json`.

- Any new finding fails immediately.
- When you fix legacy debt, the validator reports a `STALE` entry until you lock the gain in:
  ```sh
  python3 -m tools.validators.check_python_invariants --write-baseline
  python3 -m tools.validators.check_oss_hygiene --write-baseline
  ```
- `--write-baseline` refuses to increase any count unless `--allow-growth` is explicitly passed.
- Inline exemptions require a non-empty reason (`# swallow: exempt <reason>`, `# timeout: exempt <reason>`, `# tmp-path: exempt <reason>`, `// rs-invariant: exempt <reason>`). Empty reasons fail strictly.
- Commit-trailer exemptions: `Assert-Weakened: <reason>` and `Test-Exempt: <reason>`.
- Optional local-only denylist: place regex patterns (one per line) in `.git/info/forbidden-terms.txt` or set `TEST_AUDIT_FORBIDDEN_TERMS_FILE` to block local/internal terms without storing them in tracked files.
