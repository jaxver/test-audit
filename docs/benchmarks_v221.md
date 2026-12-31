# `test-audit` v2.2.1 Benchmarks

This document records the frozen 5-fold `climb_cv` bake-off, one-shot sealed holdout evaluations, the read-only `v1_holdout` label-shift diagnostic, and `climb_cv`-derived cascade routing cutoffs for release `v2.2.1`.

## 1. 5-Fold `climb_cv` Bake-Off (`v2_train_pool_v221.jsonl`, `n=5,162`, `pos=1,647`, `631` repos)

| Candidate & Head | Cal-Ens PR-AUC (`unw / wt`) | `Δwt` vs `v2.1` (`p`) | `P@R25` | `Brier` | `tau_block` (`TP/Flag`, `wP`, `wLCB`) | Monotone → `+lang_platt` (`unw / wt`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `direct_v21_clean` (`36` feat, `d=5, c=0.3`) | `0.7010 / 0.6479` | `-0.0021 (0.736)` | `0.8443` | `0.1534` | `0.943` (`54/57`, `0.952`, `0.887`) | `0.7013 / 0.6320` → `0.7164 / 0.6466` |
| `direct_v221_clean` (`43` feat, `d=5, c=0.3`) | `0.7018 / 0.6494` | `-0.0006 (0.558)` | `0.8408` | `0.1528` | `0.962` (`34/36`, `0.952`, `0.856`) | `0.7011 / 0.6295` → `0.7151 / 0.6433` |
| `Run A (frozen6)` + `gbdt d=5 c=0.5` | `0.7165 / 0.6743` | `+0.0243 (0.036)` | `0.8374` | `0.1470` | `0.888` (`116/129`, `0.911`, `0.862`) | `0.7113 / 0.6438` → `0.7165 / 0.6469` |
| `llrd (0.85, Ep 2)` + `gbdt d=5 c=0.5` | `0.7231 / 0.6823` | `+0.0323 (0.012)` | `0.8583` | `0.1464` | `0.905` (`109/117`, `0.906`, `0.848`) | `0.7195 / 0.6515` → `0.7241 / 0.6532` |
| **`cross_v221_unfrozen_contrastive` + `gbdt d=5 c=0.5`** | **`0.7435 / 0.7027`** | **`+0.0527 (0.000)`** | **`0.8710`** | **`0.1403`** | **`0.886` (`187/206`, `0.917`, `0.882`)** | **`0.7295 / 0.6599` → `0.7319 / 0.6606`** |

Per-language empirical-Bayes Platt offsets (`cross_v221_unfrozen_contrastive` + `gbdt_cross_d5_c05`, global monotone fit on `climb_cv` `random_control`): `python: -0.1083`, `csharp: -0.2234`, `typescript: +0.0507`, `rust: +0.1633`.

Frozen per-language `tau_block` thresholds from `climb_cv` OOF:
- Python: `0.886` (`40/42`, `wP=0.966`, `wLCB=0.870`)
- TypeScript: `0.780` (`293/333`, `wP=0.902`, `wLCB=0.870`)
- Rust: `0.825` (`10/10`, `wP=1.000`, `wLCB=0.859`)
- C#: `null` (prioritized in Tier-3 `--check --verify` via Priority 2A at `p >= 0.75`)

## 2. One-Shot Sealed Holdout Evaluation (Exact 5-Fold Ensemble)

Evaluated once with zero threshold or model adjustments against sealed SHA-256 manifests and `v2.2.1` in-memory re-extraction (`logit_proba` parity `max_abs_diff = 0.0` vs `climb_cv` OOF).

| Evaluation Set (`n`, `pos`, base rate) | `incumbent_4m` | `direct_v221_calens` | `direct_v221_mono_lang` | `cross_v221_calens_lang` | **`cross_v221_mono_lang`** | `cascade (tau_route=0.15)` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`holdout_v2`** (`748`, `132`, `17.6%`) | `0.2356` (`P@R25=0.292`) | `0.4221` (`+0.187`) | **`0.4540`** (`+0.218`, `p=0.0000`) | `0.4988` (`+0.263`, `p=0.0000`) | **`0.5008`** (`+0.265`, **`P@R25=0.674`**, `Brier=0.118`) | `0.4767` (`54.5%` routed) |
| **`canary_dev`** (`1,114`, `255`, `22.9%`) | `0.3184` (`P@R25=0.342`) | `0.4062` (`+0.088`) | **`0.4620`** (`+0.144`, `p=0.0435`) | `0.5142` (`+0.196`, `p=0.0095`) | **`0.5170`** (`+0.199`, **`P@R25=0.653`**, `Brier=0.154`) | `0.5061` (`72.6%` routed) |
| **`v1_holdout`** (`614`, `74`, `12.1%`, v1 labels) | `0.2167` (`P@R25=0.317`) | `0.1340` (`-0.083`) | `0.1360` (`-0.081`) | `0.1327` (`-0.084`) | `0.1336` (`-0.083`) | `0.1300` (`62.4%` routed) |

### Per-Language PR-AUC on `holdout_v2` (`incumbent_4m` → `cross_v221_mono_lang`)
- **Python:** `0.3524` → **`0.6354`** (`+0.2830`)
- **TypeScript:** `0.3885` → **`0.6309`** (`+0.2424`)
- **Rust:** `0.1418` → **`0.4294`** (`+0.2876`, `3.0×`)
- **C#:** `0.1989` → **`0.2171`** (`+0.0182`) — remains the weakest language due to single-mutant `S <= 1` noise (`42.9%` of C# rows) and DI/overload indirection; targeted by v3 Stages 2–3.

### Frozen `by_lang_tau_block` Precision on Sealed Sets
- **`holdout_v2`:** TS **`6/6` (`100.0%`, `12.5%` recall)** — **`0` false positives** across `748` rows.
- **`canary_dev` (`cross_v221_calens_lang`):** TS **`22/24` (`91.7%`)**, Rust **`1/1` (`100%`)** — **`23/25` (`92.0%`, `LCB90=0.822`)**.
- **`v1_holdout`:** **`0/0`** — **`0` false positives**.

## 3. Read-Only `v1_holdout` Label-Shift Diagnostic

The drop vs `incumbent_4m` on `v1_holdout` (`0.1336` vs `0.2167`) is driven by the v1-vs-v2 label-definition shift: v1 treated crash kills (`C > 0, A == 0`) as `OK`, whereas v2 `(S, A, C)` labels them `DEFECT`. Read-only inspection of `v1_holdout` features shows:
- Top-20 highest-`p_v221` rows (`mean_p_v221 = 0.645` vs `mean_p_4m = 0.153`): `16` Python / `4` C#, only `2/20` labeled `DEFECT` under v1; **`13/20` had `sut_ret_value_assert_count == 0`**, **`4/20` were `mock_verify_only_oracle`**, and **`2/20` had `sut_ret_smoke_assert_count > 0`**.
- Top-50 highest-`p_v221` rows (`mean_p_v221 = 0.539` vs `mean_p_4m = 0.137`): `6/50` labeled `DEFECT` under v1; `19/50` had `sut_ret_value_assert_count == 0`, `4/50` were `mock_verify_only_oracle`, `5/50` had smoke assertions, `2/50` had `static_signals.assertions == 0`.
- Across all `614` `v1_holdout` rows, **`mock_verify_only_oracle` had `0.0%` positive rate under v1 labels** (`0.000` pos vs `0.007` neg), while `sut_ret_value_assert_count == 0` was nearly flat (`0.189` pos vs `0.156` neg). Note `v1_holdout` does not store per-mutant `(S, A, C)` counts, so exact crash-only vs value-survival splits cannot be reconstructed from the sealed JSONL alone.

## 4. Mode-Specific Fixed `tau_route` Cascade Cutoffs (`climb_cv` OOF Only)

Replacing batch-quantile (`top 20%`) routing with fixed Stage-1 probability thresholds preserves Gate-4 single-file determinism:

| Mode | `tau_route` | `climb_cv` Routed | `tau_block` TP Retention | `tau_audit` TP Retention |
| --- | :---: | :---: | :---: | :---: |
| **`tau_route_block`** | **`0.55`** | `18.7%` (`967/5,162`) | **`187/187` (`100.00%`)** | `1,000/1,114` (`89.77%`) |
| **`tau_route_audit`** | **`0.20`** | `57.4%` (`2,961/5,162`) | **`187/187` (`100.00%`)** | **`1,091/1,114` (`97.94%`)** |
| `tau_route_balanced` | `0.15` | `66.7%` (`3,441/5,162`) | `187/187` (`100.00%`) | `1,107/1,114` (`99.37%`) |
