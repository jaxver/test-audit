# test-audit

[![CI](https://github.com/jaxver/test-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/jaxver/test-audit/actions/workflows/ci.yml)

Part of [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack).

Tests often stay green while verifying nothing. AI coding agents and fast refactors introduce zero-assertion checks, stripped fault tests, and weak assertions that execute changed lines without failing when behavior breaks.

`test-audit` is a deterministic Rust CLI for **Python, C#, TypeScript/TSX, and Rust** with two distinct modes:

- **`test-audit gate` (v4.0 — PR & CI counterexample gate):** verifies only changed diff hunks ($\Delta S \cup \Delta T$) without loading ML weights. Filters arid boilerplate, selects at most one mutant per changed line, runs single-build warm runners (single-threaded Python 3.12+ PEP 669 `fork()` zygote, Rust `shm` + `posix_spawn`, direct `.NET 10/11` MTP worker with canary poison detection, warm Node/Vitest host), and checks Claim-vs-Trace fault contracts plus anti-gaming rename guards.
- **`test-audit triage` (v3.2.1 — cold static backlog ranking):** scores untouched suites with zero builds using tree-sitter AST/taint analysis, `--suite-rollup` (default ON), a packaged pure-Rust GBDT bundle, optional dynamic `--verify`, and optional pure-Rust FP16 `candle` neural scoring (`--model-tier cascade|deep`).

Example `test-audit gate --diff origin/main --format agent-compact` output:

```text
[FAIL] PSEUDO_TESTED_DIFF backend/services/pricing.py:256 `len(samples) < 2` -> `len(samples) <= 2` (outcome=survived, reached=33, probes=33, ms=412, tests=[test_exact_two_sample_spread,...])
[FAIL] UNEXERCISED_CONTRACT tests/test_store.py:212 test_sidecar_writes_are_atomic (class=strict_fault, claim=atomic, traced_error_branches=0, fault_mocks=0)
[FAIL] CANNOT_FAIL_NO_ASSERT tests/UiScaleTests.cs:48 CaptureVisualEvidence_MatchesConfiguredDirectory
```

Start in CI with `--fail-on deterministic` (blocks zero-assertion tests, deletions, assertion weakening, and unexercised fault contracts while reporting diff-site mutant survivors as `[WARN]`), then graduate to `--fail-on all`:

```sh
cargo build --release
./target/release/test-audit gate --root /path/to/project --diff origin/main --fail-on deterministic --format agent-compact
./target/release/test-audit triage --root /path/to/project --model-bundle auto --json
```

Static `triage` and `--no-exec` scans never import or run scanned tests.

## Build & Run

Build from source (Rust toolchain required; Git for tracked-file discovery), or install a wheel via `pip install .` (maturin):

```sh
cargo build --release
./target/release/test-audit --root /path/to/project --json
```

The Python reference remains runnable with `python testaudit.py --root /path/to/project` (Python 3.11+, no runtime dependencies). Conformance is checked with:

```sh
python conformance/run.py -- "$PWD/target/release/test-audit"
```

## Packaged Zero-Python Bundles (`models/`)

No external server, PyTorch runtime, or scratch directory is required:

| Bundle | Size | Usage |
| --- | ---: | --- |
| `models/direct_v32_mono_lang_bundle.json` | `3.3 MiB` | Stage-1 v3.2 native GBDT (`51` `v3.2` features + empirical-Bayes per-language Platt offsets). Default for `--model-bundle auto` (or an explicit path; override via `TEST_AUDIT_MODEL_BUNDLE`). |
| `models/direct_v221_mono_lang_bundle.json` | `3.0 MiB` | Legacy Stage-1 fallback (`43` `v22_clean` features), used only when the v3.2 bundle is absent. |
| `models/v32_cascade_config.json` | `547 B` | v3.2 `climb_cv`-only cascade routing cutoffs (`tau_route_block=0.40`, `tau_route_audit=0.20`). |
| `models/v221_cascade_config.json` | `679 B` | Legacy v2.2.1 routing cutoffs (`tau_route_block=0.55`, `tau_route_audit=0.20`, `tau_route_balanced=0.15`). |
| `models/v32_site_ranker_bundle.json` | `225.9 KiB` | Stage-3 v3.2 pure-Rust mutant ranker (`53`-feature `site_gbdt_native` + hierarchical `(lang, op)` priors, loaded by `--verify`; disable via `TEST_AUDIT_SITE_BUNDLE=off`). |
| `models/v3_site_ranker_bundle.json` | `202.7 KiB` | Legacy Stage-3 ranker fallback (`0.25 * site_gbdt_native + 0.75 * op_freq`). |

```sh
# v4.0 changelist-scoped deterministic gate (also default when --diff + --check are combined)
test-audit gate --root /path/to/project --diff origin/main --format agent-compact
test-audit gate --root /path/to/project --diff staged --max-diff-mutants 25 --gate-budget-ms 60000

# v3.2.1 cold static repository triage (--suite-rollup is ON by default; --no-suite-rollup opts out)
test-audit triage --root /path/to/project --model-bundle auto --json
test-audit triage --root /path/to/project --model-bundle auto --check --explain

# Diff-scoped static triage: changed tests, impacted SUTs, and BASE->HEAD assertion weakening
test-audit triage --root /path/to/project --diff origin/main --json
test-audit --root /path/to/project --diff staged --check --allow-new

# Stage-3 dynamic micro-mutation referee + RIPR-guided hardening payload
test-audit triage --root /path/to/project --model-bundle auto --verify --harden-json harden.json --check
```

## Changelist-Scoped Verification Gate (`test-audit gate`)

`test-audit gate` (also invoked automatically when `--diff` and `--check` are passed without `triage` or explicit v3 static/verify flags) verifies only changed production hunks ($\Delta S$) and touched tests/helpers ($\Delta T$) without loading Stage-1 GBDT or `student.safetensors` weights:

1. **Bidirectional $\Delta S \cup \Delta T$ slicing & arid filtering:** extracts changed executable AST nodes in $\Delta S$, suppresses logging/telemetry, capacity hints, formatting plumbing, defensive tautologies, and clock/ID fallbacks, tags `DefensiveGuard` sites (crediting guarded exception fallthroughs as `AssertKill`), and picks at most one mutant per changed line ranked by `models/v32_site_ranker_bundle.json` (capped by `--max-diff-mutants`, default `25`).
2. **Sibling-inclusive dependency cone:** traces untouched sibling tests inside touched test files plus reverse-dependent test targets (`--max-test-targets`, `--exclude-e2e`). Zero-reach sites block as `UNCOVERED_IN_SCOPED_SUITE` only when the cone is complete, and warn as `UNCOVERED_OUTSIDE_SCOPE` when targets were omitted (upgradeable via `--strict-cone`).
3. **Single-build per-language runners:** pre-pool single-threaded Python 3.12+ fork zygote (`ml/zygote_py.py`, PEP 669 `sys.monitoring` trace + `PrewarmedSpawnPool` fallback), Rust `shm` bitmap + `posix_spawn`, direct `.NET 10/11` xunit.v3/MTP runner with two-tier CLR state isolation (`TA_MUTANT_ID=0` canary poison detection on stateless assemblies; isolated process execution on UI/stateful assemblies), and warm TypeScript/Vitest host. Bounded by `--gate-budget-ms` (default `60000` post-build); unprobed tail sites degrade to advisory `VERIFICATION_INCONCLUSIVE`.
4. **Deterministic delta-T & contract checks:** enforces 4-language `CANNOT_FAIL_NO_ASSERT`, dynamic baseline `SILENT_EARLY_RETURN`, BASE→HEAD `ASSERTION_WEAKENED` and `TEST_DELETED`, two-class Claim-vs-Trace `UNEXERCISED_CONTRACT` (`strict_fault` vs `validation_claim`), and anti-gaming `CONTRACT_CLAIM_STRIPPED` rename detection (acknowledgable via `Contract-Renamed: <justification>` commit trailer).
5. **Machine-readable proof output (`--format agent-compact|json|text`):** emits single-line verdict records (`PSEUDO_TESTED_DIFF`, `UNCOVERED_IN_SCOPED_SUITE`, `UNCOVERED_OUTSIDE_SCOPE`, `VERIFICATION_INCONCLUSIVE`, `CANNOT_FAIL_NO_ASSERT`, `SILENT_EARLY_RETURN`, `UNEXERCISED_CONTRACT`, `CONTRACT_CLAIM_STRIPPED`, `ASSERTION_WEAKENED`, `TEST_DELETED`, or `[PASS] gate ok: ...`). Pass `--no-exec` to run static slicing and diff checks without launching language runners.

## Model Tiers & Optional Neural Weights (`--model-tier fast|cascade|deep`)

- **`fast` (default):** packaged Stage-1 `direct_v32` native GBDT only. Zero Python, no downloads.
- **`cascade`:** scores with `fast`, then routes rows at or above `tau_route_audit` (`0.20` in `models/v32_cascade_config.json`; `57.08%` of `climb_cv` OOF rows at `98.68%` audit-TP retention) through the optional v3.2 neural student. Under `--diff`, only `test_modified` tests are routed; siblings stay on `fast` for full-suite context.
- **`deep`:** scores every eligible row with the neural student.

The neural weights are optional, MIT-licensed, and published separately at [huggingface.co/jaxver/test-audit](https://huggingface.co/jaxver/test-audit) (tag `v3.2.1`). Python, C#, Rust, and TypeScript all guard `tau_block = 1.01`, routing ML flags to `model-audit` + `--verify`.

```sh
cargo build --release --features neural  # or neural-cuda / neural-metal
huggingface-cli download jaxver/test-audit --revision v3.2.1 --local-dir ~/.cache/test-audit/models/v3.2
test-audit --root /path/to/project --model-tier cascade --check
test-audit --root /path/to/project --model-tier deep --check
```

Model directory resolution: `--neural-model-dir DIR` > `TEST_AUDIT_MODEL_CACHE` > `$HOME/.cache/test-audit/models/v3.2` (falling back to `v2.2.1` when the v3.2 directory is absent). Without `--features neural`, `cascade`/`deep` shell out to `ml/v2/score_student_cli.py` (`TEST_AUDIT_PYTHON`, `TEST_AUDIT_NEURAL_SCRIPT`). `--model-tier` cannot be combined with `--model-endpoint` or `--dump-pairs`.

## Key Modes & CLI Flags

- **`gate` / `triage` subcommands:** `test-audit gate` runs the v4.0 changelist-scoped verification engine (`--diff <ref|staged>`, `--diff-committed-only`, `--format agent-compact|json|text`, `--fail-on all|deterministic|structural|contracts|none`, `--max-diff-mutants N`, `--gate-budget-ms MS`, `--strict-cone`, `--max-test-targets N`, `--exclude-e2e`, `--language LANG`, `--no-exec`). `test-audit triage` runs v3.2.1 static scoring with `--suite-rollup` enabled by default (`--no-suite-rollup` opts out).
- **Default / `--json` / `--check`:** Static rules + JSON output (`path`, `test`, `line`, `rule`, `hint`, `category`). Exit codes: `0` success, `1` blocking finding / baseline violation, `2` tool error.
- **`--dump-pairs [--repo-id ID]`:** Byte-identical JSONL extraction across Python, C#, TypeScript/TSX, and Rust (`BTreeMap`/`BTreeSet` deterministic ordering, `O(1)` tree-sitter line positions, intra-SUT backward field slices, Pinto assertion/mock metrics, raw `assertion_sites`).
- **`--model-bundle <PATH|auto> [--explain]`:** Pure-Rust Stage-1 scoring (`direct_v32_mono_lang_bundle.json`, `direct_v221_mono_lang_bundle.json` fallback), emitting lazy TreeSHAP top reason tags on non-`ok` findings (`--explain` includes all rows).
- **`--model-tier fast|cascade|deep [--neural-model-dir DIR]`:** Selects Stage-1-only, routed, or full neural scoring (see Model Tiers above).
- **`--suite-rollup` / `--no-suite-rollup`:** Enabled by default under `test-audit triage`: aggregates per-SUT checked field coverage and branch pressure across sibling tests, cutting single-test false positives and raising signal on real suites; requires non-empty `sut_return_fields` (`field_cov_defined`) before suppressing focused-sibling audits.
- **`--diff <base_ref|staged> [--diff-committed-only] [--diff-strict-sut] [--include-reverse-deps] [--max-reverse-dep-files N]`:** Defaults to PR-touched tests (`test_modified`, same-file `helper_modified`, and pure deletions) plus 6 BASE→HEAD assertion-weakening transitions (including asserting cross-file helpers). Pass `--include-reverse-deps` to opt into transitive `sut_modified` and cross-file helper fan-out (capped at `25` files by default).
- **`--verify [--verify-top-k N] [--verify-cache PATH] [--strict-unverified] [--verified-only] [--show-unverified-audit]`:** Runs isolated `(S, A, C)` micro-mutation refereeing over shortlisted flags using `models/v32_site_ranker_bundle.json` (`v3_site_ranker_bundle.json` fallback) and `ml/mining/schemata_v3.py` (`redundancy_2kill` sound fault matrix). Requires `SURVIVED >= 1` for `verified-defect` (demoting crash-only kills to non-blocking `verify_crash_only`), and suppresses unverified/unprobed `model-audit` rows under `--verify` / `--check` unless `--show-unverified-audit` is passed.
- **`--harden-json PATH`:** Emits RIPR-guided hardening guidance (`add_boundary_input`, `verify_side_effect_or_triage_equivalent`, `strengthen_assertion`).
- **`--model-endpoint URL [--model-threshold P]`:** Optional external scoring endpoint (mutually exclusive with `--model-bundle` and `--dump-pairs`).

## Rules

Blocking under `--check`:

- `py-cannot-fail`: an assertion that is true whatever the code does (`len(x) >= 0`, `x or True`, `isinstance(x, type(x))`, `assert True`).
- `py-source-grep`: the test reads source text and only probes it.
- `py-xfail-non-strict`: an xfail that passes whether or not the bug is fixed.

Reported, never blocking:

- `py-no-assert`, `cs-no-assert`, `rs-no-assert`, `ts-no-assert`: nothing can fail the test (deterministic zero-assertion detection active in multi-language `--diff`, `--model-bundle`, `--model-tier`, and `--verify` scans, with framework, attribute, and asserting-helper guards).
- `py-weak-only`: every assertion is a non-null, type or non-empty check.

## Optional baseline

Default mode only reports; findings don't change the exit status. To stop blocking findings from growing without requiring a cleanup first:

```sh
test-audit --update-baseline --allow-new
test-audit --check
```

Review and commit `.test-audit-baseline.json` (`--baseline PATH` overrides it). The check fails when a per-file, per-rule count increases and prompts you to record reductions with `--update-baseline`.

## Benchmarks

- **v4.0 changelist-scoped gate (`gate` vs `triage`, 15-PR monorepo hardening, concurrency-neutral CPU metrics & dogfooding):** [docs/benchmarks_v4.md](docs/benchmarks_v4.md)
- **v3.2 5-fold OOF, `candle` parity, sealed holdouts & Stage-3:** [docs/benchmarks_v32.md](docs/benchmarks_v32.md)
  - `v3.2 deep` beats `v2.2.1 student_lang` by `+0.0233` PR-AUC on repo-disjoint `holdout_v2` (`0.5321` vs `0.5088`), with `11/12` `tau_block` TP (`Py:5/5, TS:6/7`; the one FP is a TS `expect(sigs).toEqual([])` negative check); `v3.2 fast` alone blocks `9/9` (`100%`, `0` FP).
  - Pure-Rust `candle` parity vs PyTorch `fp16`: `0` pair-text/tier mismatches, `max_z_fp16 = 0.006435`, `max_p_exact = 2.220e-16`.
  - Stage-3 `v32_site_ranker_bundle.json`: `0.7309` MRR / `2.007` probes vs XMT `3.351`; C# `0.7987` MRR.
  - Human-audited production snapshot: `v3.2 cascade` lifts C# `DELETE` recall from `0.0%` to `45.5%` and cuts `--diff --suite-rollup` cascade wall time `4.5×–10.8×` when scoped to diff-touched tests.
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
- Run Rust checks with `cargo test` and `cargo test --features neural`, and Python suites with `pytest ml/tests/test_zygote_py.py` plus `python -m unittest discover` across `ml/mining/tests`, `ml/v2/tests`, `ml/v3/tests`, and `ml/v32/tests`.

## Related

- [agentic-dev-stack](https://github.com/jaxver/agentic-dev-stack)
- [spec-kit-evidence](https://github.com/jaxver/spec-kit-evidence)
- [agent-guardrails](https://github.com/jaxver/agent-guardrails)

MIT. See [LICENSE](LICENSE).
