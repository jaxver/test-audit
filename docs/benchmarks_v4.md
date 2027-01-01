# test-audit v4.0 Changelist Gate Benchmarks

## 1. Why v4.0 Splits `gate` From `triage`

Static ML scoring (`v3.2.1 triage`, `--suite-rollup` ON) works well for offline backlog ranking (`LR+ = 5.716` on the human-audited snapshot in [benchmarks_v32.md](benchmarks_v32.md)). In live pull-request gating, however, two structural limits appeared during a 15-PR blind-audited monorepo evaluation:

1. **Base-rate shift on static ML alerts:** when live PR defect rates drop to `1–2%`, raw Stage-1 static probabilities produce too many unverified alerts for a blocking merge check.
2. **Whole-SUT single-test mutation false survivors:** mutating all lines of a 400-line service against one focused edge-case test guarantees surviving mutants on unrelated branches covered by sibling tests.

`test-audit gate` (v4.0) solves both directly without loading Stage-1 GBDT or neural weights. It slices only changed production hunks ($\Delta S$) and touched tests/helpers ($\Delta T$), filters arid boilerplate, selects at most one mutant per changed line (`models/v32_site_ranker_bundle.json`), traces sibling-inclusive workspace cones in two stages (Stage A direct ring, then Stage B outer reverse cone), probes mutants in warm per-language runners using the shared `(S, A, C)` verdict algebra, and enforces deterministic structural and Claim-vs-Trace fault contracts.

## 2. 15-PR Monorepo Evaluation (`v4.0` Baseline vs `v4.0.1` Hardened)

All 15 pull requests (mixed Python + C# application monorepo, `--gate-budget-ms 60000`, `--max-diff-mutants 25`) ran in isolated detached worktrees with zero worktree modifications (`any_dirty_changed = false`) and 100% 2-pass SHA-256 identical site selection (`all_det_2pass_ok = true`).

Because wall-clock time varies with parallel load and out-of-process build queues, `v4.0.1` reports concurrency-neutral process-tree metrics via `os.wait4`: CPU time (`cpu_s = user + sys`, excluding remote daemon compile CPU), peak RSS (`max_rss_mb`), and deterministic work counts (`selected_sites`, `arid_suppressed`, `probes_run`).

### Aggregate Before vs After (15 PRs)

| Metric | v4.0 Baseline (`52d7de1`) | v4.0.1 Hardened | Change |
| --- | ---: | ---: | ---: |
| Selected diff sites | `209` | `206` | `-3` |
| Arid boilerplate sites suppressed | `12` (`5.4%`) | `115` (`35.8%`) | `+103` (`+30.4 pp`) |
| `Killed` (verified assertions) | `58` | `93` | **`+35` (`+60.3%`)** |
| `PseudoTestedSurvived` (blocking) | `48` | `26` | **`-22` (`-45.8%`)** |
| `PseudoTestedCrashOnly` (blocking) | `4` | `5` | `+1` |
| `UncoveredInScopedSuite` (blocking) | `26` | `8` | **`-18` (`-69.2%`)** |
| **Total blocking diff-site alerts** | **`78`** | **`39`** | **`-39` (`-50.0%`)** |
| `UncoveredOutsideScope` (advisory) | `29` | `24` | `-5` |
| `VerificationInconclusive` (advisory) | `44` | `50` | `+6` |
| Deterministic catches (`no-assert`, `deleted`, `contract`) | `4` (`0` FP) | `5` (`0` FP) | `+1` (`0` FP) |
| `assertion_weakening` / `SilentEarlyReturn` FPs | `0` / `0` | `0` / `0` | `0` |
| 2-pass `--no-exec` SHA-256 determinism | `15/15` | `15/15` | `100%` |
| Timeouts / dirty worktree leaks | `0` / `0` | `0` / `0` | `0` |
| Median `cpu_s` (`os.wait4`) / Total `cpu_s` | n/a (wall-only) | `32.42s` / `753.32s` | measured |
| Peak RSS (`max_rss_mb`) / Total `probes_run` | n/a | `354.4 MiB` / `374` | measured |

### Per-PR Breakdown (`v4.0.1`, Anonymized by Stack Profile)

| PR | Stack | Sites (Arid) | Killed | Survived | CrashOnly | Uncov In | Uncov Out | Inconc | Probes | CPU (`s`) | Peak RSS (`MiB`) | Det. Alerts |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| PR-01 | Py + C# | `25` (`67`) | `0` | `0` | `0` | `0` | `6` | `19` | `0` | `46.58` | `187.9` | `2` deleted, `1` contract |
| PR-02 | C# | `22` (`0`) | `11` | `5` | `0` | `0` | `6` | `0` | `17` | `46.70` | `204.1` | `0` |
| PR-03 | Py | `3` (`2`) | `1` | `1` | `0` | `1` | `0` | `0` | `9` | `16.86` | `112.6` | `0` |
| PR-04 | Py | `3` (`2`) | `1` | `1` | `0` | `1` | `0` | `0` | `9` | `19.20` | `120.1` | `0` |
| PR-05 | Py | `3` (`2`) | `1` | `1` | `0` | `1` | `0` | `0` | `9` | `20.21` | `115.1` | `0` |
| PR-06 | Test-only | `0` (`0`) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `11.74` | `192.5` | `0` |
| PR-07 | Py + C# | `25` (`0`) | `23` | `0` | `0` | `0` | `0` | `2` | `41` | `58.51` | `201.0` | `0` |
| PR-08 | Test-only | `0` (`0`) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `6.98` | `102.6` | `0` |
| PR-09 | Test-only | `0` (`0`) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `11.03` | `197.6` | `0` |
| PR-10 | Test-only | `0` (`0`) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `21.31` | `354.4` | `0` |
| PR-11 | Py | `25` (`7`) | `10` | `1` | `0` | `0` | `0` | `14` | `21` | `81.28` | `194.4` | `0` |
| PR-12 | Py | `25` (`12`) | `13` | `4` | `3` | `5` | `0` | `0` | `49` | `32.42` | `142.9` | `0` |
| PR-13 | Py + C# | `25` (`6`) | `15` | `7` | `1` | `0` | `0` | `2` | `144` | `185.38` | `204.9` | `0` |
| PR-14 | Py + C# | `25` (`9`) | `7` | `5` | `0` | `0` | `12` | `1` | `62` | `137.29` | `250.9` | `1` contract |
| PR-15 | C# | `25` (`8`) | `11` | `1` | `1` | `0` | `0` | `12` | `13` | `57.80` | `260.0` | `1` no-assert |

### Root-Cause Audit of the 78 Baseline Blocking Sites

Auditing all `78` blocking diff-site alerts from `52d7de1` showed `41 / 78` (`52.6%`) stemmed from five concrete runner/arid defects and `37 / 78` (`47.4%`) were genuine test or assertion gaps:

- **`importlib.util.spec_from_file_location` bypass (`16` FPs):** standalone scripts loaded by path bypassed `sys.meta_path`. Intercepting `spec_from_file_location` lifted PR-12 from `3 -> 13` Killed and cut `Survived` from `16 -> 4`.
- **Single-`.csproj` incidental UI reach (`11` FPs) + skipped unit project (`2` FPs):** sorting non-UI unit assemblies ahead of UI test hosts and batching the top 3 cone-matched projects lifted PR-15 from `0 -> 11` Killed (`Survived` `10 -> 1`, `Uncov Out` `15 -> 0`) and PR-13 from `8 -> 15` Killed.
- **Uncompiled standalone `.csproj` marked `Complete` (`5` FPs):** tracking per-site compilation membership downgraded sites in non-test standalone tools to advisory `UncoveredOutsideScope` (`PR-01`: `6 -> 0` `Uncov In`).
- **Missing arid boilerplate rules (`7` FPs):** suppressing `pathlib.Path / "str"` (`*` flip), string concatenation `+` (`-` flip), IEEE-754 float epsilon strictness (`1e-9`), and declarative UI/DI wiring raised arid suppression from `5.4%` to `35.8%` and eliminated all 3 `CrashOnly` path-division FPs on PR-03/04/05.
- **Two-stage cone & incremental streaming (`PR-11`):** moving upfront full-cone tracing to Stage A (direct ring, capped at 45–60% of budget) followed by immediate Stage A probing and chunked Stage B with per-test NDJSON streaming lifted PR-11 from `0 -> 10` Killed (`25 -> 14` Inconclusive).
- **`PEP 669` `id(code)` GC address reuse (`ml/zygote_py.py`):** CPython freed `<module>` and `<class>` body `CodeType` objects and reused their addresses (`588` collisions across `2,361` unique IDs in a single 3-file pytest run), silently dropping `LINE` events (`SilentEarlyReturn` false positive + missed production reaches). Keying `local_codes` and `retry_code_cache` directly on `CodeType` objects removed the false `SilentEarlyReturn` on PR-13, lifted PR-13 `Killed` from `14 -> 15` (`Survived` `9 -> 7`), and is now permanently guarded in pre-commit by `tools/static_guards.py` (`TA001`).

## 3. Cross-Stack Dogfooding (Rust & Heavy Python)

| Target | Runner Path | Sites (Arid) | Verdicts | Probes | CPU (`s`) | Peak RSS (`MiB`) | Notes |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `test-audit` (`HEAD~1..HEAD`, detached worktree) | Rust `shm` bitmap + `posix_spawn` | `10` (`9`) | `1` Killed, `5` Survived, `4` Inconclusive | `18` | `49.82` | `925.5` | Stage A traced `34/43` tests within 60% ceiling and probed `18` times inside 40% reserve; `dirty_changed = false`. |
| Multi-package quantitative Python repo (`Polars` + `DuckDB`, `HEAD~4..HEAD`) | Python 3.12+ fork zygote (`Threads=1`) | `15` (`0`) | `15` Inconclusive (`GateBudgetExceeded`) | `0` | `44.36` | `355.9` | Parent stayed at `Threads=1` (`dirty_changed = false`); heavy cold import batches exceeded the 60s trace budget and degraded cleanly to `0` false `Uncov In`. Single-thread `Polars` + `DuckDB` + `asyncio` 25-probe stress test passes deterministically in `ml/tests/test_zygote_py.py`. |

## 4. Recommended CI Rollout & Release Notes

- **Pre-commit (`< 1s`):** run `test-audit gate --diff staged --no-exec --fail-on deterministic` alongside `tools/static_guards.py`, `ruff`, and `cargo clippy --all-targets -- -D warnings` (see `.pre-commit-config.yaml`).
- **PR CI (Phase 1 — hard gate on deterministic defects, advisory diff counterexamples):**
  ```sh
  test-audit gate --diff origin/main --fail-on deterministic --format agent-compact
  ```
- **PR CI (Phase 2 — full changelist mutation gate):**
  ```sh
  test-audit gate --diff origin/main --fail-on all --format agent-compact
  ```
- **Optional `triage` neural weights (`src/neural.rs`):** cold-cache downloads target Hugging Face tag `--revision v3.2.1` (`huggingface.co/jaxver/test-audit`). Ensure the `v3.2.1` tag is published on Hugging Face before pushing any branch whose download hint points to `--revision v3.2.1`.
