# `test-audit` v3.0 Benchmarks & Release Evidence

All Stage 3 and Wave B/C evaluations below were measured on `feat/v3-suite-prover` with zero holdout or canary leakage. External production-suite audits were executed strictly read-only against a pinned git snapshot.

---

## 1. Stage 1 — Checked Coverage, Pinto Metrics & Determinism

Re-extracted across a read-only **1,496-row** production test-smell audit (`1,347` Python, `149` C#) comparing pre-`w25a` vs `w25a` (`src/dump/fields.rs` intra-SUT backward slicing + `src/rollup.rs` `field_cov_defined` guard):

| Signal | Before (`w19`) | After (`w25a`) | Delta |
| --- | ---: | ---: | --- |
| `sut_return_fields` non-empty | `353` (`23.60%`) | **`575` (`38.44%`)** | **`+62.9%`** |
| `sut_field_slice_lines` coverage | — | **`575 / 575` (`100.0%`)** | — |
| `passthrough_return_fields` | — | `428` (`28.61%`) | — |
| `observed_return_fields` | `294` (`19.65%`) | `305` (`20.39%`) | `+3.7%` |
| `exact_value_assert_count` | — | `1,058` (`70.72%`) | — |
| `relational_assert_count` | — | `309` (`20.66%`) | — |
| `presence_only_assert_count` | — | `158` (`10.56%`) | — |
| `mock_scope_logic` / `external` / `infra` | — | `285` (`19.05%`) / `62` (`4.14%`) / `47` (`3.14%`) | — |

### Rollup Impact (`field_cov_defined` Guard)

| Metric | `w19` Baseline | `w25a` (`field_cov_defined`) |
| --- | ---: | ---: |
| Arm 2 masked `DELETE` regressions | `6` | **`3` (`-50%`)** |
| Arm 1 masked `DELETE` regressions | `2` | **`1` (`-50%`)** |
| Matched-only Arm 2 masked `DELETE`s | `2` | **`1` (`-50%`)** |
| Arm 2 `KEEP` FPs rescued | `70` | `44` |
| Lens A `FPR@tau` (Arm 2 → Arm 4) | `0.2722` → `0.2146` | `0.2722` → `0.2360` |
| Lens A `Recall@tau` (Arm 2 → Arm 4) | `0.2157` → `0.1765` | `0.2157` → `0.1961` |

### Extractor Performance & Determinism
- **`O(N^2) → O(1)` row lookup (`51df3ba`):** Replacing byte-prefix newline scanning in `src/dump/fields.rs` with `node.start_position().row` and lazy `control_header_lines` reduced re-extraction of all `1,496` rows (including 1 MB `resolved_sut` entries) from stalled (`>120 s` at row 25) to **`22.20 s`**.
- **`--dump-pairs` determinism:** Switching `sut_symbol_names`, `expr_calls_sut` (earliest `(pos, short)` match), taint tracking maps/sets in `src/dump/taint.rs`, and `observer_queries` sets in `src/dump/mod.rs` to `BTreeMap`/`BTreeSet` eliminated the `124 / 18,067` SipHash-order variance across consecutive full-repo `--dump-pairs` runs (**`0` differing rows**, byte-identical SHA-256).

---

## 2. Stage 2 — Matrix Soundness (`ml/mining/schemata_v3.py`)

Evaluated across **26** multi-test fault matrices (edge-case guard fallthrough + symmetric duplicate cluster + 25 empirically parameterized SUT matrices):

| Mode | Probes Executed | Saved vs Full | Redundancy Mismatches | Safe Suppression |
| --- | ---: | ---: | ---: | --- |
| `full_attribution` | `2,065` | `0.00%` | reference | — |
| **`redundancy_2kill`** | **`1,276`** | **`38.21%`** | **`0`** | verified |
| `fast_survivor` | `712` | `65.52%` | N/A | `26 / 26` (`redundant_tests = None`) |

---

## 3. Stage 3 — Honest 5-Fold PMT Bake-Off (Real Outcomes Only)

Trained and evaluated on **5,587** real behavioral mutant outcomes (`SURVIVED` / `ASSERT_KILL`; zero inferred `S=0` kills, zero synthetic twins, zero Java `Defects4J` data). Provenance parity gate passed: `op_jaccard = 0.8333`, `shared_op_site_frac = 0.9833`, `span_len_ratio = 0.955`, `before_empty_only == random`. Leak audit confirmed **`cross_fold_repo_overlap = 0`** and **`cross_fold_dup = 0`**.

**Common Intersection (`326` mixed SUTs / `3,653` unique real sites, tie-aware):**

| Ranker | Hit@1 | Hit@3 | MRR | Probes to 1st Survivor | Runtime |
| --- | ---: | ---: | ---: | ---: | --- |
| `span_len_only` | `0.1690` | `0.6349` | `0.4448` | `3.219` | — |
| `xmt_heuristic` (`return*` first) | `0.2175` | `0.6609` | `0.4738` | `3.157` | — |
| `random` / `before_empty_only` | `0.2598` | `0.6660` | `0.4983` | `3.095` | — |
| `site_head_continuous` (137M) | `0.4080` | `0.8681` | `0.6443` | `2.146` | GPU |
| `site_gbdt_native` (pure Rust) | `0.5074` | `0.8195` | `0.6888` | `2.147` | **`0.093 ms/site`** |
| `site_head_anchored_768` (137M) | `0.5092` | `0.8834` | `0.6964` | `2.009` | GPU |
| `op_freq_only` (OOF raw op) | `0.5302` | `0.8489` | `0.7001` | `2.131` | — |
| `ens_0.5anch_0.5gbdt` | `0.5491` | **`0.8957`** | `0.7232` | `1.933` | GPU+CPU |
| `ens_equal_anch_gbdt_op` | `0.5706` | `0.8681` | `0.7360` | **`1.914`** | GPU+CPU |
| **`0.25 * site_gbdt_native + 0.75 * op_freq`** | **`0.5922`** | **`0.8795`** | **`0.7405`** | **`1.934`** | **`<0.1 ms/site` CPU** |

### Key Takeaways
1. **Fixed-Anchor Segment RoPE (`anchored_768`: `p_sut = 768 + local_idx`) beat `continuous` RoPE by `+0.0521` MRR and `+0.1012` Hit@1** across 5-fold repo-disjoint CV.
2. **Naive XMT (`return*` first) performed worse than random** on real behavioral outcomes (`0.4738` vs `0.4983` MRR).
3. **Pure-CPU `0.25 * site_gbdt_native + 0.75 * op_freq` (`models/v3_site_ranker_bundle.json`, `202.7 KiB`)** beat standalone 137M `site_head_anchored_768` (`0.7405` vs `0.6964` MRR) and cut probes to first survivor by **`-38.7%`** vs XMT (`3.157 → 1.934`) with zero PyTorch runtime dependency. Pure-Rust `src/site_ranker.rs` matches Python across all `5,587` real site vectors with **`max_abs_diff = 5.551e-17`** at **`0.021 ms/site`** (debug build).

| Language (`mixed_rows`) | `xmt_heuristic` MRR | `site_gbdt_native` MRR | `anchored_768` MRR | **`0.25*gbdt + 0.75*op` MRR** | 3-Way Ens MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python (`103`) | `0.4702` | `0.6778` | `0.6916` | `0.6982` | **`0.7277`** |
| TypeScript (`174`) | `0.4935` | `0.7092` | `0.7160` | **`0.8003`** | `0.7651` |
| Rust (`43`) | `0.4146` | `0.6549` | `0.6516` | `0.6278` | **`0.6576`** |
| C# (`6`) | `0.3873` | `0.5278` | `0.5278` | `0.5417` | **`0.5972`** |

---

## 4. Wave B/C Deterministic Layers

| Layer | Coverage / Result | Latency / Overhead |
| --- | --- | --- |
| **Rotten Green runtime liveness** (`ml/mining/rotten_green.py`) | **`9 / 9`** controlled cases (`5 / 5` planted rotten caught, **`0 / 4` FP** on healthy/smoke/expected-raises); parametrized `partially_executed → executed` | Selective baseline pass (Python trace hook) |
| **PIE/RIPR attribution** (`ml/mining/ripr_schemata.py`) | **`9 / 9`** controlled cases (`3` `non_infected`, `3` `non_propagated`, `3` `unrevealed_oracle`, incl. `negate-condition` on `if`/`elif`/`IfExp` + short-circuit safety) | **`0.199 ms`** median probe |
| **BASE→HEAD `--diff` weakening** (`src/diff.rs`) | **`8 / 8` (`100%`)** across Python, TypeScript, Rust, and C#; **`0 / 3` (`0%`) FP** on benign refactors | **`16–20 ms`** |
| **Test-order dependence** (`ml/mining/order_probe.py`) | **`27 / 27` `stable` (`0` FP)** on real suite file; **`1 / 1`** planted `order-dependent-victim` caught | `0.458 s` (`2.93×` baseline pytest) |
| **Outside-method mutations** (`py_mutator.py`, `csharp_mutator.py`) | Python: **`+21,643` mutants** (`+10.8%`, `1,021 / 1,612` SUTs); C#: **`+190` mutants** (`47 / 730` SUTs); Rust `const`/`static` deferred | `1.97×` Python AST enum (`3.87 → 7.61 ms`) |

---

## 5. Packaged Frozen Bundles (`models/`)

| File | Size | Role |
| --- | ---: | --- |
| `models/direct_v221_mono_lang_bundle.json` | `3.0 MiB` | Zero-Python Stage-1 `direct_v221_clean` native GBDT bundle (`43` `v22_clean` features + empirical-Bayes per-language Platt offsets); passed explicitly via `--model-bundle` |
| `models/v221_cascade_config.json` | `679 B` | Fixed `climb_cv`-only Stage-1 cascade routing cutoffs (`tau_route_block=0.55`, `tau_route_audit=0.20`, `tau_route_balanced=0.15`) |
| `models/v3_site_ranker_bundle.json` | `202.7 KiB` | Auto-loaded Stage-3 pure-Rust mutant ranker (`0.25 * site_gbdt_native + 0.75 * op_freq`, `53` features, `27` ops, `global_op_prior = 0.2917`) |

---

## 6. Known Limitations & Follow-Ups
- **C# Stage 3 sample size:** Only `6` C# mixed SUTs fell in the `site_head` common intersection; harvesting additional real C# outcomes will tighten C# confidence intervals.
- **Sibling-test kill matrix:** `evaluate_sibling_test_ordering` is implemented and unit-tested; benchmarking it empirically against `SAPIENT` affinity requires multi-test sibling kill matrices beyond single-test rows.
- **Rust `const`/`static` outside-method mutations:** Deferred pending compile-time specialization alternatives to `OnceLock` schemata.
