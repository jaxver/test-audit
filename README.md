# test-audit

[![CI](https://github.com/jaxver/test-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/jaxver/test-audit/actions/workflows/ci.yml)

Part of [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack).

A fast, deterministic Rust CLI for structural test-quality auditing across **Python, C#, TypeScript/TSX, and Rust**. It combines AST static rules, intra-function taint and checked-coverage field slicing, a packaged zero-Python Stage-1 GBDT bundle, diff-scoped assertion-weakening checks, and optional dynamic micro-mutation verification (`--verify`) backed by a pure-Rust Stage-3 mutant ranker.

It never reads test names, comments, or formatting, and neither imports nor runs scanned tests unless you explicitly pass `--verify`.

## Build & Run

Build the Rust binary (Rust toolchain required; Git for tracked-file discovery):

```sh
cargo build --release
./target/release/test-audit --root /path/to/project
./target/release/test-audit --root /path/to/project --json
```

Or build/install a wheel with `pip install .` (maturin, `bin` bindings) and invoke `test-audit`. The Python reference remains runnable with `python testaudit.py --root /path/to/project` (Python 3.11+, no runtime dependencies). Conformance is checked with:

```sh
python conformance/run.py -- "$PWD/target/release/test-audit"
```

## Packaged Zero-Python Bundles (`models/`)

No external server, PyTorch runtime, or scratch directory is required:

| Bundle | Size | Usage |
| --- | ---: | --- |
| `models/direct_v221_mono_lang_bundle.json` | `3.0 MiB` | Stage-1 native GBDT (`43` `v22_clean` features + empirical-Bayes per-language Platt offsets). Pass `--model-bundle auto` (or an explicit path; override via `TEST_AUDIT_MODEL_BUNDLE`). |
| `models/v221_cascade_config.json` | `679 B` | Fixed `climb_cv`-only routing thresholds (`tau_route_block=0.55`, `tau_route_audit=0.20`, `tau_route_balanced=0.15`). |
| `models/v3_site_ranker_bundle.json` | `202.7 KiB` | Stage-3 pure-Rust mutant ranker (`0.25 * site_gbdt_native + 0.75 * op_freq`, auto-loaded by `--verify`; disable via `TEST_AUDIT_SITE_BUNDLE=off`). |

```sh
# Zero-Python Stage-1 triage with lazy TreeSHAP reasons
test-audit --root /path/to/project --model-bundle auto --check --explain

# Suite-level checked-coverage rollup (field slices + field_cov_defined guard)
test-audit --root /path/to/project --model-bundle auto --suite-rollup --json

# Diff-scoped check: changed tests, impacted SUTs, and BASE->HEAD assertion weakening
test-audit --root /path/to/project --diff origin/main --json
test-audit --root /path/to/project --diff staged --check --allow-new

# Stage-3 dynamic micro-mutation referee + RIPR-guided hardening payload
test-audit --root /path/to/project --model-bundle auto --verify --harden-json harden.json --check
```

## Key Modes & CLI Flags

- **Default / `--json` / `--check`:** Static rules + JSON output (`path`, `test`, `line`, `rule`, `hint`, `category`). Exit codes: `0` success, `1` blocking finding / baseline violation, `2` tool error.
- **`--dump-pairs [--repo-id ID]`:** Byte-identical JSONL extraction across Python, C#, TypeScript/TSX, and Rust (`BTreeMap`/`BTreeSet` deterministic ordering, `O(1)` tree-sitter line positions, intra-SUT backward field slices, Pinto assertion/mock metrics, raw `assertion_sites`).
- **`--model-bundle <PATH|auto> [--explain]`:** Pure-Rust Stage-1 scoring (`direct_v221_mono_lang_bundle.json`), emitting lazy TreeSHAP top reason tags on non-`ok` findings (`--explain` includes all rows).
- **`--suite-rollup`:** Aggregates per-SUT checked field coverage and branch pressure across sibling tests; requires non-empty `sut_return_fields` (`field_cov_defined`) before suppressing focused-sibling audits.
- **`--diff <base_ref|staged> [--diff-committed-only] [--diff-strict-sut]`:** Selects modified tests (including pure deletions), tests targeting modified SUTs, and flags 6 BASE→HEAD assertion-weakening transitions.
- **`--verify [--verify-top-k N] [--verify-cache PATH] [--strict-unverified]`:** Runs isolated `(S, A, C)` micro-mutation refereeing over shortlisted flags using `models/v3_site_ranker_bundle.json` and `ml/mining/schemata_v3.py` (`redundancy_2kill` sound fault matrix).
- **`--harden-json PATH`:** Emits RIPR-guided hardening guidance (`add_boundary_input`, `verify_side_effect_or_triage_equivalent`, `strengthen_assertion`).
- **`--model-endpoint URL [--model-threshold P]`:** Optional external scoring endpoint (mutually exclusive with `--model-bundle` and `--dump-pairs`).

## Rules

Blocking under `--check`:

- `py-cannot-fail`: an assertion that is true whatever the code does (`len(x) >= 0`, `x or True`, `isinstance(x, type(x))`, `assert True`).
- `py-source-grep`: the test reads source text and only probes it.
- `py-xfail-non-strict`: an xfail that passes whether or not the bug is fixed.

Reported, never blocking:

- `py-no-assert`: nothing can fail the test.
- `py-weak-only`: every assertion is a non-null, type or non-empty check.

## Optional baseline

Default mode only reports; findings don't change the exit status. To stop blocking findings from growing without requiring a cleanup first:

```sh
test-audit --update-baseline --allow-new
test-audit --check
```

Review and commit `.test-audit-baseline.json` (`--baseline PATH` overrides it). The check fails when a per-file, per-rule count increases and prompts you to record reductions with `--update-baseline`.

## Benchmarks

- **v2.2.1 sealed holdouts & `climb_cv` bake-off:** [docs/benchmarks_v221.md](docs/benchmarks_v221.md) (`holdout_v2` PR-AUC `0.2356 → 0.5008`, `0` false-positive blocks across `holdout_v2` and `v1_holdout`).
- **v3.0 checked coverage, matrix soundness, honest 5-fold Stage-3 PMT & determinism:** [docs/benchmarks_v3.md](docs/benchmarks_v3.md)
  - `sut_return_fields` non-empty `+62.9%` (`100%` slice coverage); `field_cov_defined` halved masked `DELETE` regressions (`6 → 3` Arm 2, `2 → 1` Arm 1) while rescuing `44` `KEEP` FPs.
  - `--dump-pairs` determinism: `0 / 18,067` differing rows (byte-identical SHA-256).
  - `schemata_v3.py` `redundancy_2kill`: `38.21%` probes saved with `0` matrix mismatches (`fast_survivor`: `65.52%` saved).
  - Pure-CPU `0.25 * site_gbdt_native + 0.75 * op_freq`: `0.7405` MRR / `0.5922` Hit@1 / `1.934` probes (`-38.7%` vs naive XMT `3.157`), `max_abs_diff = 5.551e-17` Rust-vs-Python parity at `0.021 ms/site` (debug).
  - Deterministic Wave B/C layers: Rotten Green `9/9` (`0/4` FP), PIE/RIPR `9/9`, `--diff` weakening `8/8` across 4 languages (`0/3` benign FP), `order_probe.py` `27/27` stable (`0` FP, `1/1` planted victim caught).

## Scope and limits

- Static rules are heuristic; unresolved assertion helpers can produce false positives.
- Scan a trusted checkout. Nothing is uploaded unless you explicitly pass `--model-endpoint`.
- Run Rust checks with `cargo test` and Python suites with `python -m unittest discover` across `ml/mining/tests`, `ml/v2/tests`, and `ml/v3/tests`.

## Related

- [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack)
- [spec-kit-evidence](https://github.com/jaxver/spec-kit-evidence)
- [agent-guardrails](https://github.com/jaxver/agent-guardrails)

MIT. See [LICENSE](LICENSE).
