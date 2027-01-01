# `test-audit` v3.2 Benchmarks & Phase 4 Validation

This document records the `v3.2` multi-language training pool (`9,587` total / `8,972` binary rows across `551` repositories), out-of-fold calibration and threshold verification, pure-Rust `candle` runtime parity, one-shot sealed holdout evaluations, Stage-3 site-ranking / SAPIENT benchmarks, and anonymized production-suite checks.

---

## 1. Stage-1 Training Pool & 5-Fold Out-of-Fold Calibration (`climb_cv`)

- **Pool:** `9,587` rows (`551` repositories; `3,455` `DEFECT`, `5,517` `OK`, `615` `MIXED`), `51` deterministic AST + taint features (`schema_version: "v3.2"`), plus `3,376` language-stratified assertion-weakened contrastive twins (`0` `cannot_fail` post-reextraction).
- **Holdout firewall:** `0` owner or repository overlap with `holdout_v2`, `v1_holdout`, or the external production audit suite.
- **Model family:**
  - `direct_v32` (`models/direct_v32_mono_lang_bundle.json`): 5-fold repo-disjoint XGBoost (`51` features), per-fold Platt + `random_control` empirical-Bayes language offsets (`prior_strength=30.0`).
  - `student_v32` (optional weights from [huggingface.co/jaxver/test-audit](https://huggingface.co/jaxver/test-audit) revision `v3.2.0`: `huggingface-cli download jaxver/test-audit --revision v3.2.0 --local-dir ~/.cache/test-audit/models/v3.2`): 137M `NomicBert` (`CodeRankEmbed`, MIT) backbone with boilerplate-pruned `[LANG=...] [TEST] ... [SUT] ...` pairs and `anchored_768` RoPE, distilled 5-to-1 from 5-fold out-of-fold teacher logits (`z_student_oof`) into a single `fp16` Safetensors file (`114` tensors, `261 MiB`) paired with a locked 5-fold OOF 52-feature fusion GBDT (`max_depth=4`, `colsample_bytree=0.5`, `reg_lambda=10.0`, `min_child_weight=10`, `max_bin=64`, `z_jitter_sigma=0.008`, compact tree parity `max_abs_diff = 3.51e-7`).

### Full 5-Fold Out-of-Fold (`n=8,972`, `pos=3,455`)

| Model | PR-AUC | ROC-AUC | Brier | C# (`2,492`) | Rust (`3,021`) | TS (`2,231`) | Python (`1,228`) | `tau_block` (`TP/Flag`, Prec) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `direct_v32` (`raw_oof`) | `0.6968` | `0.7938` | `0.1780` | `0.5264` | **`0.6976`** | `0.7782` | `0.7366` | — |
| `direct_v32` (`cal_oof`) | `0.6857` | `0.7838` | `0.1914` | `0.5264` | **`0.6976`** | `0.7782` | `0.7366` | `194` flagged (`Py: 52`, `TS: 234`, `C#: null`, `Rust: null`) |
| `student_v32` (`z_oof` alone) | `0.5980` | `0.7264` | `0.2447` | `0.4778` | `0.5641` | `0.7439` | `0.6629` | — |
| **`student_v32` fusion (`raw_oof`)** | **`0.7133`** | **`0.8046`** | **`0.1736`** | **`0.5767`** | `0.6887` | **`0.8007`** | **`0.7753`** | — |
| `student_v32` fusion (`cal_oof`) | `0.7064` | `0.7981` | `0.1831` | **`0.5767`** | `0.6887` | **`0.8007`** | **`0.7753`** | **`458/508` (`90.16%`)** |

**Per-language `student_v32` OOF thresholds (after `random_control` EB offsets):**
- **C#:** `tau_block = 1.01` (**fallback-guarded sentinel** — initially `0.7136`, `21/23 = 91.30%` on OOF, guarded to match Rust after a read-only audit flagged a valid layout test as `model-block`, so C# routes through `model-audit` + `--verify`), `tau_audit = 0.4634` (`265/395`, `67.1%`).
- **Python:** `tau_block = 0.7832` (`92/102`, `90.20%`), `tau_audit = 0.3419` (`247/368`, `67.1%`).
- **TypeScript:** `tau_block = 0.7730` (`345/383`, `90.08%`), `tau_audit = 0.3227` (`813/1,229`, `66.2%`).
- **Rust:** `tau_block = 1.01` (**fallback-guarded sentinel** to prevent low-precision global fallback blocks; `direct_v32` peaks at `32/38 = 84.2%`), `tau_audit = 0.2962` (`876/1,325`, `66.1%`).

**Cascade routing cutoffs (`models/v32_cascade_config.json`, `climb_cv` OOF only):**
- `tau_route_block = 0.40`: `28.33%` routed (`2,542/8,972`), **`458/458` (`100.0%`)** `tau_block` TP retention.
- `tau_route_audit = 0.20`: `57.08%` routed (`5,121/8,972`), **`2,172/2,201` (`98.68%`)** `tau_audit` TP retention.

### `1,803`-Row Internal Canary Subset (Exact Same Split as Phase 3B/3C)

| Model | PR-AUC | ROC-AUC | Brier | C# (`610`) | Rust (`621`) | TS (`316`) | Python (`256`) | `tau_block` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `direct_v32` (`raw_oof`) | `0.7006` | `0.8146` | `0.1671` | `0.5208` | `0.7397` | `0.7527` | **`0.8140`** | — |
| `student_v32` fusion (`raw_oof`) | **`0.7305`** | **`0.8331`** | **`0.1587`** | **`0.6168`** | **`0.7405`** | **`0.7952`** | `0.7970` | — |
| `student_v32` fusion (`cal_oof`) | `0.7211` | `0.8264` | `0.1655` | **`0.6168`** | **`0.7405`** | **`0.7952`** | `0.7970` | **`54/56` (`96.43%`)** |

*(In-sample fusion stacking previously produced `brier=0.1973`, `690` block flags at `64.4%` precision, and a `-0.0783` Python PR-AUC drop; nested 5-fold OOF fusion eliminated all three defects.)*

---

## 2. Pure-Rust `candle` Runtime Parity

Verified via `cargo test --release --features neural v32_neural_smoke_parity_from_env` on the production `fp16` `v3.2` bundle (`32` stratified rows across all 4 languages, checking both pre-tokenized `score_ids` and byte-exact Rust `pair_texts_v32_pruned` formatting):

| Metric | Measured | Gate |
| --- | ---: | ---: |
| `pair_text_mismatches` | **`0`** | `== 0` |
| `tier_mismatches` | **`0`** | `== 0` |
| `max_z_fp32` (vs reloaded `fp16` weights cast to `fp32`) | **`0.000015`** | `< 0.002` |
| `max_z_fp16` (vs PyTorch `fp16` CUDA) | **`0.006435`** | `< 0.015` |
| `max_p_exact` (5-model compact fusion GBDT) | **`2.220e-16`** | `< 1e-12` |
| `max_p_e2e` | **`0.000000`** | `< 0.02` |

All `3,121` Phase 4 neural scores (`2,476` holdout rows + `645` audit-snapshot routed rows) were executed end-to-end through pure-Rust `candle` (`10` shards × `RAYON_NUM_THREADS=2`, `1,254.9s` wall time).

---

## 3. One-Shot Sealed Holdout Evaluation

All sealed splits were re-extracted strictly in scratch space (`extractor_version = "3.2"`) with zero writes to `MANIFEST.sha256`-verified sealed archives.

### A. Strictly Repo-Disjoint `holdout_v2` (`n=748`, `pos=132`, `17.6%`)

| Model | PR-AUC | ROC-AUC | Brier | `P@R25` | `tau_block` (`TP/Flag`) | Routed | Python (`234`) | TS (`158`) | Rust (`237`) | C# (`119`) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `v2.2.1 direct_mono` | `0.4540` | — | `0.1250` | `0.5789` | — | `0.0%` | — | — | — | — |
| `v2.2.1 cross_mono` (5-fold) | `0.5008` | — | `0.1181` | `0.6735` | `6/6` (`100%`) | `100.0%` | `0.6354` | `0.6309` | **`0.4294`** | `0.2171` |
| `v2.2.1 student_lang` | `0.5088` | — | — | — | — | `100.0%` | `0.6326` | `0.6447` | **`0.4605`** | `0.1850` |
| `v3.2 fast` (`direct_v32`) | `0.4911` | `0.7718` | `0.1234` | `0.5862` | **`9/9` (`100.0%`)** (`Py:5/5, TS:4/4`) | `0.0%` | `0.6850` | `0.5825` | `0.2690` | `0.1953` |
| `v3.2 cascade_block` (`0.40`) | `0.5079` | `0.7813` | `0.1196` | `0.6600` | `11/12` (`91.7%`) (`Py:5/5, TS:6/7`) | `17.1%` | `0.7013` | `0.6118` | `0.3576` | `0.2482` |
| `v3.2 cascade_audit` (`0.20`) | `0.5238` | `0.7903` | `0.1181` | **`0.6667`** | `11/12` (`91.7%`) (`Py:5/5, TS:6/7`) | `39.3%` | **`0.7217`** | `0.6173` | `0.3747` | `0.2611` |
| **`v3.2 deep` (`candle`)** | **`0.5321`** | **`0.8035`** | **`0.1164`** | **`0.6667`** | **`11/12` (`91.7%`)** (`Py:5/5, TS:6/7`) | `100.0%` | `0.7082` | **`0.6593`** | `0.3735` | **`0.2682`** |
| *Diagnostic: `v3.2` backbone only* | `0.4187` | `0.7420` | `0.1404` | `0.4857` | `17/21` (`81.0%`) | `100.0%` | `0.4638` | `0.7121` | `0.2256` | **`0.4051`** |

Highlights on `holdout_v2`:
- **`v3.2 deep` beats `v2.2.1 student_lang` by `+0.0233` PR-AUC (`+0.0781` over `v2.2.1 direct_mono`)**, with **`v3.2 fast` alone gaining `+0.0371` over `v2.2.1 direct_mono`** and blocking **`9/9` (`100%`, `0` FP)** in zero-Python mode.
- **C# jumped `+0.0832`** (`0.1850 -> 0.2682` fused; **`0.4051` standalone neural backbone**, suggesting substantial remaining headroom in v3.3 C# fusion weighting), and **Python jumped `+0.0756` to `+0.0891`** (`0.6326 -> 0.7082–0.7217`).
- **Rust regressed `-0.0870` vs `v2.2.1 student_lang`** (`0.4605 -> 0.3735`), consistent with the shift in compiled-harvest Rust training distribution and `v3.2` Rust `z_oof` under-fitting.

*(Read-only audit of the 1 `holdout_v2` `tau_block` FP: a TypeScript empty-array negative check `expect(sigs).toEqual([])` at `p=0.7735` vs `tau_block=0.7730`; left untouched with zero holdout tuning.)*

### B. `canary_dev` (`n=1,114`, `pos=255`, `22.9%`) — *Partial In-Pool Reference*

> **Disclosure:** `v3.2`'s pool builder ran `hillclimb.partition(..., canary_frac=0.2, seed=0)` *after* dropping `161` blocked holdout rows (`1,145` canary IDs vs `v2.2.1`'s `1,114`), shifting the 20% draw by `37` repos. Consequently, `351/1,114` (`31.5%`) `canary_dev` rows overlapped `v32_stage1_pool.jsonl`, while **`763/1,114` (`68.5%`, `pos=161`) remained strictly out-of-sample**:
> - Strictly OOS `763`-row `canary_dev` subset: `v32_fast` PR-AUC **`0.5092`** (`ROC=0.7860`, `Brier=0.1395`), `v32_cascade_audit` **`0.5160`** (`ROC=0.7764`, `Brier=0.1424`), `v32_deep` **`0.5153`** (`ROC=0.7757`, `Brier=0.1427`).
> - `holdout_v2` (`748` rows, `158` repos, `154` owners) and `v1_holdout` (`614` rows, `20` repos, `20` owners) were verified **`0` row, `0` repo, `0` owner overlap** with `v32_stage1_pool.jsonl` (and `0` repo/`0` owner overlap with `v32_site_pool_e1.jsonl`).

| Model | PR-AUC | ROC-AUC | Brier | `P@R25` | `tau_block` (`TP/Flag`) | Routed |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `v2.2.1 direct_mono` *(OOS for v2.2.1)* | `0.4620` | — | `0.1614` | `0.5517` | — | `0.0%` |
| `v2.2.1 student_lang` *(OOS for v2.2.1)* | `0.5115` | — | — | — | `23/25` (`92.0%`, `cross_calens_lang`) | `100.0%` |
| `v3.2 fast` *(in-pool)* | `0.6188` | `0.8367` | `0.1291` | `0.7959` | `22/28` (`78.6%`) | `0.0%` |
| `v3.2 cascade_block` *(in-pool)* | `0.6578` | `0.8397` | `0.1246` | `0.8583` | `51/62` (`82.3%`) | `26.4%` |
| `v3.2 cascade_audit` *(in-pool)* | `0.6466` | `0.8318` | `0.1299` | `0.8583` | `51/62` (`82.3%`) | `57.3%` |
| `v3.2 deep` *(in-pool)* | `0.6445` | `0.8278` | `0.1309` | `0.8583` | `51/62` (`82.3%`) | `100.0%` |

### C. `v1_holdout` (`n=614`, `pos=74`, `12.1%`, Legacy Crash-Tolerant Labels)

| Model | PR-AUC | ROC-AUC | Brier | `P@R25` | `tau_block` (`TP/Flag`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `v2.2.1 direct_mono` | `0.1360` | — | `0.1302` | `0.1638` | `0/0` |
| `v2.2.1 student_lang` | `0.1298` | — | — | — | `0/0` |
| `v3.2 fast` | `0.1181` | `0.4858` | `0.1435` | `0.1344` | `0/1` (`1` Python FP) |
| `v3.2 cascade_audit` | `0.1171` | `0.4868` | `0.1441` | `0.1403` | `0/2` (`2` Python FPs) |
| `v3.2 deep` (`candle`) | `0.1184` | `0.4973` | `0.1439` | `0.1364` | `0/2` (`2` Python FPs) |

*(As documented in `docs/benchmarks_v221.md`, `v1_holdout` labels treat crash-only kills as `OK`, inverting labels on vacuous tests that trigger crashes. Audit of the 2 `v3.2` Python `tau_block` FPs on `v1_holdout`: valid void side-effect and `pytest.raises(ValueError, match=...)` tests — not crash-only — where the neural backbone strongly predicted `OK` (`z=-1.395`, `z=-1.446`) while `sut_ret_value_assert_count == 0` pushed fusion slightly above `0.7832`.)*

---

## 4. Stage-3 Mutant-Site Ranking & SAPIENT Sibling-Test Ordering

- **Pure-Rust default Stage-3 ranker (`models/v32_site_ranker_bundle.json`, `n=461` mixed SUTs, 5-fold OOF):**
  - Tuned hierarchical `(lang, op)` empirical-Bayes blend: **`0.7309` MRR**, `0.5640` Hit@1, `0.8785` Hit@3, **`2.007` probes** (vs XMT heuristic `3.351`).
  - Per language: C# **`0.7987` MRR** (`1.518` probes, `n=164`), Rust `0.6842` (`2.275`, `n=153`), Python `0.7266` (`2.297`, `n=64`), TS `0.6848` (`2.263`, `n=80`).
  - Rust parity: `max_abs_diff = 2.776e-17` (`64` rows).
- **Stage-3 internal canary bake-off (`n=61` mixed SUTs: `33` C#, `28` Rust; leak-free `train_repos`-only priors):**
  - `gbdt_only`: **`0.8620` MRR** (`1.311` probes; C# `0.8662`, Rust **`0.8571`**).
  - `gbdt_plus_op` (`0.25/0.75`): `0.8429` MRR (`1.361` probes; C# `0.8308`, Rust **`0.8571`**).
  - `tri_blend` (`span_head + gbdt + op`): `0.8320` MRR (`1.525` probes; **C# `0.9167` / `1.212` probes**, Rust `0.7321`).
  - `span_only`: `0.7446` MRR (`1.869` probes) vs `op_prior` `0.5981` (`2.475`) and `xmt` `0.5115` (`2.852`).
  - Pure-Rust GBDT (`models/v32_site_ranker_bundle.json`) remains the shipped default.
- **SAPIENT inner-loop sibling-test ordering (`808` compiled matrices, `92.4%` selector / `96.8%` lookup coverage):**
  - All `1,866` mutants: **`1.670`** probes vs `1.835` random (**`-8.9%`**) and `1.838` alphabetical (**`-9.1%`**).
  - Mixed-only `1,386` mutants (`239` matrices): **`1.903`** probes vs `2.124` random (**`-10.4%`**) and `2.128` alphabetical (**`-10.6%`**) — Rust **`-10.8%`** (`n=1,009`), C# **`-8.5%`** vs random / **`-10.7%`** vs alphabetical (`n=377`).

---

## 5. Anonymized External Production Suite (Strictly Read-Only)

### A. `1,496`-Row Human-Audited Snapshot (`KEEP=1,216`, `DELETE=153`; `1,347` Python, `149` C#)

| Arm | Overall `KEEP` FPR (`blkFP`) | Overall `DELETE` Recall (`blkTP`) | Python `FPR / Rec` | C# `FPR / Rec` |
| --- | :---: | :---: | :---: | :---: |
| `v3.0.1 fast` (`direct_v221`) | `15.87%` (`193/1,216`, `0`) | `15.03%` (`23/153`, `0`) | `0.174 / 0.162` | `0.009 / 0.000` |
| `v3.2 fast` (`direct_v32`) | `23.03%` (`280/1,216`, `20`) | `18.30%` (`28/153`, `10`) | `0.254 / 0.197` | `0.009 / 0.000` |
| **`v3.2 cascade` (`43.1%` routed)** | `25.33%` (`308/1,216`, `19`) | **`24.18%` (`37/153`, `13`)** | `0.263 / 0.225` | **`0.164 / 0.455`** |

On C# human-audited smells, `v3.2 cascade` raised `DELETE` recall from **`0.0% -> 45.5%`** (at `16.4%` `KEEP` FPR), while unlocking `model-block` catches on Python (`10–13` `DELETE` TPs).

### B. 4-PR Monorepo `--diff --suite-rollup` Suite (Uncontended Wall Time)

| PR Slice | `v3.0.1 fast` | `v3.2 fast` | `v3.2 cascade` (all siblings) | `v3.2 cascade` (diff-touched only) |
| --- | --- | --- | --- | --- |
| `diff1` (Python, small CI PR) | `2.05s` (`0`) | **`1.16s`** (`2` `model-audit`) | `82.57s` (`1` `model-audit`) | **`7.64s`** (`1` `model-audit`) |
| `diff2` (Python, large CI PR) | `4.89s` (`14` `model-audit`) | **`4.64s`** (`7` `model-audit`) | `170.84s` (`18` `model-audit`) | **`37.61s`** (`10` `model-audit`) |
| `diff3` (C#, UI ViewModel PR) | `12.23s` (`0`) | **`11.77s`** (`2` `model-audit`) | `95.48s` (`7` `model-audit`, `1` `model-block`) | **`13.08s`** (`3` `model-audit`, **`0` `model-block`**) |
| `diff4` (C#, journey replay PR) | `6.60s` (`0`) | **`5.78s`** (`0`) | `26.08s` (`4` `model-audit`) | **`4.48s`** (`0`) |

All `4` diffs emitted `0` assertion-weakening false positives under `v3.0.1 fast`, `v3.2 fast`, and `v3.2 cascade`. Scoping `--diff --model-tier cascade` neural routing strictly to `"test_modified"` tests (keeping reverse-dependency and sibling tests on `v3.2 fast` for full `--suite-rollup` context) cuts `candle` CPU wall time **`4.5×–10.8×`** (`4.48s–37.61s` end-to-end across a full monorepo with zero Python runtime dependency) and eliminates the C# `model-block` false positive on `diff3`.

---

## 6. `v3.2.1` Diff Scoping, `--verify` Gating, Python Class Slicing & Bundle Refit

`v3.2.1` addresses four production-PR findings measured across `15` open PRs on the anonymized external monorepo (`14` blind-audited PRs plus `1` previously timed-out large PR):

1. **PR-touched `--diff` defaults:** `--diff` defaults to `test_modified`, same-file `helper_modified`, and deleted tests while still parsing siblings in touched test files for `--suite-rollup`. Cross-file helper/fake fan-out and transitive `sut_modified` reverse-dependency scans sit behind `--include-reverse-deps` (`--max-reverse-dep-files 25`), while deterministic `assertion_weakening` still checks asserting cross-file helpers that lose assertions.
2. **Deterministic `assertion_weakening` fixes:** Inlined same-file `@pytest.fixture` parameters on `BASE` to match `HEAD` and required an added or retargeted mock for `prod_to_mock_bypass`; replaced raw `" or "` substring matching with AST logical-OR checks for `assertion_guarded_or_unawaited`; suppressed `assertions_deleted` when removed checks are redundant existence or reflection pre-checks and behavioral value assertions remain intact.
3. **Survivor-only `--verify` & `--check` gating:** `verified-defect` (and `--check` failure) requires at least one non-benign surviving mutant (`SURVIVED >= 1`). Crash-only kills (`S == 0, A == 0, C >= 1`) demote to non-blocking `verify_crash_only` info, value-producing `x or default()` fallback expressions are deprioritized behind branch/comparison/return mutations within `--max-mutants`, and unverified/unprobed `model-audit` rows (`no_mutants`, `no_covered_mutants`) are suppressed by default under `--verify` / `--check` unless `--show-unverified-audit` is passed (`cannot-fail`, `deleted-test`, `assertion-weakening`, `verified-defect`, and `model-block` remain active).
4. **Python class-method SUT slicing, `tau_block = 1.01`, and JSON bundle refit:** Sliced Python class instantiations (`Cls(...)`, local assignments, and 1-hop same-file fixtures/factory helpers) to `__init__`/`__new__`, invoked methods/properties, and 1-hop intra-class private callees (with zero-member class fallback matching C#), guarded Python `tau_block = 1.01` alongside C# and Rust, re-extracted only the `1,228` Python Stage-1 rows (`470` sliced, mean SUT lines `338.2 -> 89.2`) and `396` Python twins (`89` sliced, `0` `cannot_fail`) with `0` holdout/canary overlap, and refit `models/direct_v32_mono_lang_bundle.json`, `models/v32_cascade_config.json` (`tau_route_block = 0.45`, `tau_route_audit = 0.20`), and `fusion_compact.json` over the frozen `student.safetensors` backbone (per-language `z_student` variance-preserving shrinkage `rho = 0.60`, `z_jitter_sigma = 1.8`, `max_depth = 4`, `reg_lambda = 30.0`, `min_child_weight = 25`, `colsample_bytree = 0.45`, `z_student` split share `9.2%`; compact-vs-XGB `max_abs_diff = 3.80e-7`; pure-Rust release `candle` parity `0` pair-text/tier mismatches, `max_z_fp32 = 0.000015`, `max_z_fp16 = 0.006435`, `max_p_exact = 1.110e-16`, `max_p_e2e = 0.000000`).

### A. `climb_cv` 5-Fold OOF (`n=8,972`, `pos=3,455`)

*(Disclosure: `v3.2.1` refit fusion OOF uses frozen `student.safetensors` with per-language shrinkage `rho = 0.60` and `z_jitter_sigma = 1.8` tuned on strictly out-of-sample `canary_dev_v321` (`n=1,113`, `0` pool/holdout overlap, where fusion reached `0.6620` overall / `0.4206` Python PR-AUC) rather than retrained 5-fold student checkpoints.)*

| Model | `v3.2.0` Overall / Python | `v3.2.1` Refit Overall / Python | `v3.2.1` Refit Brier / ROC | Per-Language PR-AUC (`C# / Py / Rust / TS`) |
| --- | :---: | :---: | :---: | :---: |
| `direct_v32` (`raw_oof`) | `0.6968 / 0.7366` | `0.6919 / 0.7047` | `0.1791 / 0.7915` | `0.5241 / 0.7047 / 0.6933 / 0.7793` |
| `direct_v32` (`cal_oof`) | `0.6857 / 0.7366` | `0.6794 / 0.7047` | `0.1928 / 0.7804` | `tau_block = 1.01` (`C#, Py, Rust`), `0.8263` (`TS`) |
| `student_v32` fusion (`raw_oof`) | `0.7133 / 0.7753` | `0.7156 / 0.7528` | `0.1732 / 0.8051` | `0.5800 / 0.7528 / 0.6968 / 0.8081` |
| `student_v32` fusion (`cal_oof`) | `0.7064 / 0.7753` | `0.7094 / 0.7528` | `0.1815 / 0.7980` | `tau_block = 1.01` (`C#, Py, Rust`), `0.7969` (`TS`) |

### B. Sealed `holdout_v2` Read-Only Evaluation (`n=748`, `pos=132`, `234` Python)

Both pre-refit train-serve skew (`v3.2.1` frozen bundles evaluated with Python class slicing) and post-refit recovery are disclosed side-by-side (`v2_holdout_pairs.jsonl` untouched at `chmod 444`):

| Arm & Extraction Variant | `v3.2.0` Overall (Py) | `v3.2.1` Frozen Overall (Py) | `v3.2.1` Refit Overall (Py) | `v3.2.1` Refit Brier | `v3.2.1` Refit `tau_block` |
| --- | :---: | :---: | :---: | ---: | :---: |
| `fast` (`py_class_sliced`, `77` Py rows) | `0.4911` (`0.6850` unsliced) | `0.4301` (`0.5859`) | **`0.4592`** (`0.5789`) | `0.1270` | `2/2` (`TS` only) |
| `cascade` (`py_class_sliced`, `43.5%` routed) | `0.5238` (`0.7217` unsliced) | `0.4643` (`0.6458`) | **`0.4925`** (`0.6296`) | `0.1254` | `5/7` (`TS` only) |
| `deep` (`py_class_sliced`, `100%` routed) | `0.5321` (`0.7082` unsliced) | `0.4724` (`0.6117`) | **`0.5025`** (`0.6184`) | `0.1230` | `5/7` (`TS` only) |
| `fast / cascade / deep` (`reextract_only`, unsliced) | `0.4911 / 0.5238 / 0.5321` | `0.4911 / 0.5233 / 0.5316` | **`0.4996 / 0.5333 / 0.5428`** | `0.1273 / 0.1245 / 0.1221` | `2/2`, `5/7`, `5/7` (`TS`) |

Refitting recovers **`+0.0282` to `+0.0301`** PR-AUC over the pre-refit skewed bundles on sliced `holdout_v2` and exceeds `v3.2.0` across all three tiers on unsliced `holdout_v2`. The remaining `-0.03` gap between sliced and unsliced `holdout_v2` reflects a label-construct limit rather than frozen-backbone underfitting: `holdout_v2` Python class rows carry a `30.3%` (`30/99`) whole-class-mined defect rate versus `11.1%` (`15/135`) on non-class rows (mirroring `45.7%` vs `14.0%` in the training pool), while frozen `student.safetensors` OOS ROC-AUC on sliced `canary_dev` Python was invariant (`0.7321` unsliced vs `0.7318` sliced). Re-mining Python labels under sliced SUTs (not retraining `student.safetensors` on whole-class labels) is deferred to `v3.3`.

### C. Anonymized Production Snapshot §5A (`1,370` Human-Audited `KEEP`/`DELETE` Rows)

| Arm (`KEEP=1,217`, `DELETE=153`; `1,348` Py, `149` C#) | `KEEP` FPR (`blkFP`) | `DELETE` Recall (`blkTP`) | Precision | **`LR+ = TPR / FPR`** | Python `FPR / Rec / LR+` | C# `FPR / Rec / LR+` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v3.2.0 fast` (raw per-test) | `23.03%` (`20`) | `18.30%` (`10`) | `9.1%` | `0.79` | `0.254 / 0.197 / 0.78` | `0.009 / 0.000 / 0.00` |
| `v3.2.1` frozen `fast` (raw per-test) | **`7.40%`** (`0`) | `12.42%` (`0`) | **`17.4%`** | **`1.679`** | `0.082 / 0.134 / 1.637` | `0.000 / 0.000 / —` |
| `v3.2.1` refit `fast` (raw per-test) | `13.56%` (`0`) | `13.07%` (`0`) | `10.8%` | `0.964` | `0.149 / 0.141 / 0.946` | `0.009 / 0.000 / 0.00` |
| `v3.2.0 cascade` (raw per-test, `43.1%` routed) | `25.33%` (`19`) | `24.18%` (`13`) | `10.7%` | `0.95` | `0.263 / 0.225 / 0.86` | `0.164 / 0.455 / 2.77` |
| `v3.2.1` frozen `cascade` (raw per-test, `25.1%` routed) | **`10.11%`** (`0`) | `16.99%` (`0`) | **`17.5%`** | **`1.681`** | `0.093 / 0.148 / 1.596` | `0.181 / 0.455 / 2.511` |
| `v3.2.1` refit `cascade` (raw per-test, `36.5%` routed) | `17.75%` (`0`) | `18.30%` (`0`) | `11.5%` | `1.031` | `0.175 / 0.162 / 0.924` | `0.198 / 0.455 / 2.292` |
| `v3.2.1` refit `fast --suite-rollup` (all rules) | `11.09%` (`0`) | **`35.29%`** (`0`) | **`28.6%`** | **`3.182`** | `0.122 / 0.380 / 3.125` | `0.009 / 0.000 / 0.00` |

Refitting on whole-class-labeled Python rows re-weights sliced moderate-density Python tests (`215` high-defect class rows moved into `[0.02, 0.05)` assertions/line), cutting raw per-test FPR by `41%` vs `v3.2.0` (`23.0% -> 13.6%`) with `0` `model-block` FPs, though above the pre-refit frozen snapshot (`7.4%`). In practice, `--suite-rollup` reaches `LR+ = 3.182` (`28.6%` precision at `35.3%` recall), and `--verify` serves as the dynamic precision gate.

### D. Anonymized 15-PR Monorepo `--diff --suite-rollup` & `--verify` Benchmark (Sequential CPU)

| Metric (`14` Blind-Audited PRs + `1` Large PR) | `v3.2.0` | `v3.2.1` Frozen (pre-Part 1) | `v3.2.1` Refit (Part 1 + Refit) |
| --- | :---: | :---: | :---: |
| **14-PR `fast` total / median / max wall** | `686.86s / 2.35s / 239.39s` | `117.14s / 2.40s / 42.78s` | **`56.94s / 1.85s / 16.14s`** (`12.1×`) |
| **14-PR `fast` peak RSS** | `1,248.0 MiB` | `333.6 MiB` | **`110.0 MiB`** |
| **14-PR `cascade` total / median / max wall** | `881.25s / 5.54s / 287.81s` | `342.21s / 6.63s / 133.19s` | **`275.36s / 6.36s / 79.08s`** (`3.2×`) |
| **Cross-file helper PR (`fast` / `cascade`)** | `141.37s / 212.25s` | `42.78s / 133.19s` | **`4.83s / 79.08s`** (`29.3×` fast; `0` untouched alerts) |
| **Large PR (`fast` / `cascade`)** | `>300s` TO / `>300s` TO | `27.01s / 128.01s` | **`17.24s / 114.63s`** (`182.8 / 1,185.8 MiB`) |
| **14-PR `assertion_weakening` FPs / `model-block` FPs** | `10` / `14` (`fast`), `13` (`casc`) | **`0` / `0`** | **`0` / `0`** |
| **14-PR static alerts (`fast` / `cascade`)** | `90` (`3` TP) / `79` (`3` TP) `in_pr_diff` | `29` (`0` TP) / `21` (`1` TP) `in_pr_diff` | `39` (`1` TP) / `49` (`2` TP) (`100%` `in_pr_diff`) |
| **14-PR `cascade + --verify` final alerts** | not run (`269` total static) | `10` (`1` TP, `9` FP; `1` PR needed file-scoped workaround) | **`7`** (`0` alerts across `13/14` PRs; `7` `verified-defect` on `1` PR, `5` `verified_ok` refuted, `7` `verify_crash_only` demoted, `11` inconclusive, `19` unverified suppressed) |

*(Caveats on the 14-PR `--verify` run: all `14` blind-audited PRs completed end-to-end under `--diff --model-tier cascade --verify` without workarounds, while the 15th large PR hit the `420s` harness timeout across `30` `cascade` candidates. The `2` early-return guard tests that previously tripped `WEAK_ORACLE_CRASH_ONLY` flipped cleanly to `verified_ok` (`FAST_ASSERT_KILL`, `A=1, S=0`) after `or`-fallback deprioritization. All `7` surviving `verified-defect` alerts (`6` blind-labeled FP, `1` unlabeled) came from one multi-branch 400-line Python orchestrator where `4` `boolean-flip` mutations on unrelated later branches survived focused edge-case tests (`S=4, A=0, C=1`). Suppressing unverified `model-audit` also hid `1` C# zero-assertion TP whose test emitted `no_mutants` under `--verify`, pointing to a deterministic C# zero-assertion rule as the next low-noise improvement.)*
