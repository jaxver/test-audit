#!/usr/bin/env python3
"""Build compact Milestone 7 error analysis for the M6 direct_xgb depth-5 OOF scores."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from xgboost import DMatrix, XGBClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import hillclimb  # noqa: E402
import v2_features as vf  # noqa: E402

DIAGNOSES = {
    "2854": "Legit strong-negative TS test (kill=0.80) but XGB over-ranks TS + large-SUT + helper signals; one surviving ConditionalExpression at line 84 is an edge branch, not a broken oracle.",
    "3874": "Legit strong-negative timezone conversion test (kill=0.73) in a 3-test sibling cluster; model over-ranks TS + identifier overlap + SUT size; surviving conditionals/regex are outside asserted path.",
    "3875": "Sibling timezone/DST test from same file/SUT cluster as FP-2; legit strong negative; XGB identifier-overlap/TS bias, not linker mismatch.",
    "3873": "Third timezone sibling test; legit strong negative; model SUT-size/identifier-overlap/TS bias produces high p; no mock bypass or label anomaly.",
    "4139": "Strong-negative callback-not-called test (kill=1.0); taint mock_verify_only=true while label OK (legit negative assertion, not mock-bypass leak); model over-ranks TS + verify-only feature.",
    "2838": "Strong-negative command-registration smoke test (toBeDefined, 1 assertion kills 1 mutant); model over-ranks TS + SUT-smoke/return-value signals; no linker mismatch.",
    "3115": "Sparse boundary assertion (toBeNull) with 3 surviving diffs still labeled OK/VERIFIED_STRONG_NEGATIVE; model over-ranks TS + ret-value feature; possible label-policy edge case rather than a pool leak.",
    "2929": "Async HTTP-Basic request assertion via helper sentRequest; one surviving CallExpression; legit strong negative; model TS + identifier-overlap FP; helper indirection weakens direct alignment.",
    "3703": "Mock-heavy TS approval-recovery test with 3 surviving conditionals; model over-ranks TS/mocks/large SUT; assertions still cover the behavior (kill=0.73).",
    "4297": "Credential save/load round-trip test with 3 surviving conditionals but kill=0.79; legit strong negative; model TS + identifier-overlap + large-SUT FP.",
    "2622": "Small zero-branch getByeTeams([]) test with 3 surviving diffs (S=3,A=0,kill=0); label WEAK_ORACLE_CRASH_ONLY; model penalizes low SUT size/branch count and misses it.",
    "1929": "Clock::mock + RollingSummary default/snapshot test with zero mutation coverage (S=A=C=0, valid=0, filtered_uncovered=4), label MOCK_BYPASS_DEFECT; taint mock_targets_resolved_sut=false misses Clock::mock; residual mock-bypass/zero-SAC hard positive.",
    "1063": "Parametrized watchdog example smoke test patching sys.argv/time.sleep; zero SAC (S=A=C=0) but 8 static assertions; label MOCK_BYPASS_DEFECT; model under-scores due to branch=0/no kill signal despite assertions.",
    "759": "Canonical mock-bypass test: mocker.patch(arrow.api._factory.get) then asserts wrapper returns mocked value; zero SAC, label MOCK_BYPASS_DEFECT; taint mock_targets_resolved_sut=true but test_distinct_sut_calls=0 (taint link parser miss).",
    "1147": "Only shape assertions (mcpServers/name) on berry clients; 4 surviving diffs including cross-file src/berry/mcp_env.py outside resolved_sut; label WEAK_ORACLE_CRASH_ONLY; model under-scores small SUT/weak oracle.",
    "4441": "Inline-snapshot injectAtOpeningTag tests with 4 surviving diffs (S=6,A=0,kill=0); static assertions look strong (4 ret-value asserts) so model under-rates; surviving mutants not killed by snapshots.",
    "1712": "Zenith histogram test misses 2 surviving BinaryOperator diffs at line 203 (%, *); S=2,A=0,kill=0; label WEAK_ORACLE_CRASH_ONLY; model under-scores Rust low-kill branch coverage.",
    "326": "ScenarioCoverage test has static_signals.assertions=0 and one surviving return-default diff (S=1,A=0,kill=0); label VACUOUS_ZERO_KILL; low SUT chars/branch=0 pushes score down.",
    "4042": "Single behavioral assertion misses 2 surviving MethodExpression diffs (trimEnd/endsWith) at ids.ts; S=2,A=0,kill=0; label WEAK_ORACLE_CRASH_ONLY; model under-scores small low-branch TS SUT.",
    "1713": "Same zenith histogram SUT as FN-7 with 7 static assertions but 2 surviving arithmetic diffs; S=2,A=0,kill=0; model under-scores despite assertion count because no kill/outcome signal.",
}


def compact_taint(t):
    t = t or {}
    return (f"mock_passthrough={t.get('mock_passthrough_assert_count', 0)}/{float(t.get('mock_passthrough_ratio', 0.0)):.2f}, "
            f"untouched_literal={t.get('untouched_literal_assert_count', 0)}, "
            f"ret_value={t.get('sut_ret_value_assert_count', 0)}, "
            f"ret_smoke={t.get('sut_ret_smoke_assert_count', 0)}, "
            f"mock_sut={bool(t.get('mock_targets_resolved_sut'))}, "
            f"verify_only={bool(t.get('mock_verify_only_oracle'))}, "
            f"arity={float(t.get('sut_return_arity_vs_asserted', 0.0)):.2f}, "
            f"branches={t.get('sut_branch_count', 0)}, calls={t.get('test_distinct_sut_calls', 0)}")


def compact_sac(s):
    s = s or {}
    return (f"S={s.get('S', 0)}, A={s.get('A', 0)}, C={s.get('C', 0)}, "
            f"vb_valid={s.get('vb_valid', 0)}, ret_valid={s.get('ret_valid', 0)}, "
            f"del_assert_kills={s.get('del_assert_kills', 0)}, "
            f"assert_kill_rate={s.get('assert_kill_rate')}")


def load_analysis_data(pool_path, oof_path, incumbent_score_path):
    raw = [json.loads(line) for line in open(pool_path, encoding="utf-8") if line.strip()]
    rows = hillclimb.load_pool(pool_path)
    climb, _ = hillclimb.partition(rows, 0.2, 0)
    ci = np.where(climb)[0]
    cr = [rows[i] for i in ci]
    oof = json.load(open(oof_path, encoding="utf-8"))
    p = np.asarray(oof["p"], float)
    y = np.asarray(oof["y"], int)
    if oof.get("ids") != [r["id"] for r in cr]:
        raise SystemExit("oof ids do not align with climb rows")
    inc = json.load(open(incumbent_score_path, encoding="utf-8"))
    incp = np.asarray(inc["p"], float)[ci] if len(inc["p"]) == len(rows) else np.full(len(cr), np.nan)
    return raw, rows, ci, cr, p, y, oof, incp


def contribution_summary(cr, p, incp, bundle_dir, top_idx):
    X43 = np.array([vf.vector(r["record"]) for r in cr], np.float32)
    p4 = np.clip(incp, 1e-6, 1 - 1e-6)
    X = np.hstack([np.log(p4 / (1 - p4))[:, None], X43]).astype(np.float32)
    names = ["logit_p4m"] + list(vf.FEATURE_NAMES)
    models = []
    for k in range(5):
        model = XGBClassifier()
        model.load_model(str(Path(bundle_dir) / f"model{k}.ubj"))
        models.append(model)
    oof = json.load(open(Path(bundle_dir).parent.parent / "oof.json", encoding="utf-8"))
    fold = np.asarray(oof["fold"], int)
    agg = defaultdict(list)
    for idx in top_idx:
        model = models[int(fold[idx])]
        contrib = model.get_booster().predict(DMatrix(X[idx:idx + 1]), pred_contribs=True)[0]
        for name, value in zip(names, contrib[:-1]):
            agg[name].append(float(value))
    return {name: float(np.mean(np.abs(vals))) for name, vals in agg.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(HERE / "v2_pipeline_out/m6/pool_snapshot.jsonl"))
    ap.add_argument("--oof", default=str(HERE / "v2_pipeline_out/m6/direct_xgb/oof.json"))
    ap.add_argument("--incumbent-score", default=str(HERE / "v2_pipeline_out/m6/incumbent_4M/score.json"))
    ap.add_argument("--bundle-models", default=str(HERE / "v2_pipeline_out/m6/direct_xgb/bundle/models"))
    ap.add_argument("--out", default=str(HERE / "v2_pipeline_out/m6/error_analysis.md"))
    args = ap.parse_args()
    raw, rows, ci, cr, p, y, oof, incp = load_analysis_data(args.pool, args.oof, args.incumbent_score)
    neg, pos = np.where(y == 0)[0], np.where(y == 1)[0]
    fp = neg[np.argsort(-p[neg])[:10]]
    fn = pos[np.argsort(p[pos])[:10]]
    lines = [
        "# M6 direct_xgb depth-5 error analysis", "",
        "- Source: v2_pipeline_out/m6/pool_snapshot.jsonl (4,524 rows / 1,495 positives); climb_cv 3,694 rows / 1,274 positives.",
        "- Scores: v2_pipeline_out/m6/direct_xgb/oof.json (5-fold OOF Platt-calibrated direct_xgb depth 5; PR-AUC 0.7427).",
        "- Top FP = highest-probability y=0 rows; top FN = lowest-probability y=1 rows (threshold-free, not a single operating point).",
        "- canary_dev and sealed holdouts were not read for this analysis.", "",
        "## Headline findings", "",
        "- Top-10 FP are **10/10 TypeScript** and **10/10 OK / VERIFIED_STRONG_NEGATIVE**, all with assert_kill_rate >= 0.7273 and A >= 1; they are strong tests that the static feature model over-ranks.",
        "- Top-10 FN are **10/10 zero-assertion-kill positives** (A=0; assert_kill_rate 0.0 or null): 6 WEAK_ORACLE_CRASH_ONLY, 3 MOCK_BYPASS_DEFECT, 1 VACUOUS_ZERO_KILL; languages TS 3, Rust 3, Python 3, C# 1.",
        "- The split is an **outcome-versus-static gap**: sac_counts (S/A/C/kill rate) is the label driver but is deliberately not in v2_features (it would leak the mutation outcome at inference). The model learns proxies instead.",
        "- XGB contributions on the top errors are dominated by existing static features: top FP over-rank lang_typescript, al_ident_jaccard/al_ident_overlap, al_sut_chars, al_has_helpers, base_mock_setups; top FN are pushed down by low al_sut_chars, low al_ident_jaccard, low branch counts and smoke/return-value proxies.",
        "- No single missing taint ratio cleanly separates the errors; the closest static difference is already represented by count features (top FP have higher base_mock_setups 1.77 vs 0.23, helpers 0.80 vs 0.00, SUT chars 7.33 vs 5.99; top FN have higher al_assert_mentions_ratio 0.50 vs 0.00 and lower branch count 0.84 vs 2.10). Adding SAC-derived ratios would be label leakage and is not recommended.",
        "- Hygiene check: no new missed test-helper MOCK_BYPASS_DEFECT path and no missed Rust negative-guard-only row was found under the M6 filters. Residual candidate: **26 MOCK_BYPASS_DEFECT pool rows, all with zero SAC (S=A=C=0, null kill rate; 25 in climb_cv)**; 3 appear in top-10 FN (ids 1929, 1063, 759). These are heuristic/zero-mutation-evidence positives, not test-helper path leaks; flag for adjudication rather than blind quarantine.", "",
        "## Per-language extreme errors", "",
        "| language | climb rows | climb pos | top FP (id: p) | top FN (id: p) |",
        "|---|---:|---:|---|---|",
    ]
    langs = np.array([r["language"] for r in cr])
    for lang in hillclimb.LANGUAGES:
        lm = langs == lang
        lneg = neg[lm[neg]]
        lpos = pos[lm[pos]]
        top_fp = sorted(lneg, key=lambda i: -p[i])[:2]
        top_fn = sorted(lpos, key=lambda i: p[i])[:2]
        fp_s = ", ".join(f"{cr[i]['id']}: {p[i]:.3f}" for i in top_fp) or "-"
        fn_s = ", ".join(f"{cr[i]['id']}: {p[i]:.3f}" for i in top_fn) or "-"
        lines.append(f"| {lang} | {int(lm.sum())} | {int(y[lm].sum())} | {fp_s} | {fn_s} |")
    lines.append("")
    fp_contrib = contribution_summary(cr, p, incp, args.bundle_models, fp)
    fn_contrib = contribution_summary(cr, p, incp, args.bundle_models, fn)
    top_fp_contrib = sorted(fp_contrib.items(), key=lambda kv: -kv[1])[:5]
    top_fn_contrib = sorted(fn_contrib.items(), key=lambda kv: -kv[1])[:5]
    lines += [
        "Top mean |XGB contribution| on FP: " + ", ".join(f"{n} {v:.2f}" for n, v in top_fp_contrib) + ".", "",
        "Top mean |XGB contribution| on FN: " + ", ".join(f"{n} {v:.2f}" for n, v in top_fn_contrib) + ".", "",
        "## Top-10 false positives", "",
    ]
    for rank, idx in enumerate(fp, 1):
        r = cr[idx]
        raw_row = raw[int(r["id"])]
        rec = raw_row["record"]
        lines += [
            f"### FP-{rank} | id {r['id']} | p={p[idx]:.4f} | {r['language']} | {r['repo_id']}",
            f"- test: {rec.get('file_path')} :: {rec.get('test_id')}",
            f"- label={raw_row.get('label')} subtype={raw_row.get('defect_subtype')} verdict={raw_row.get('verdict_reason')} slice={raw_row.get('sampling_slice')}",
            f"- sut_file_path: {rec.get('sut_file_path')}",
            f"- sac_counts: {compact_sac(raw_row.get('sac_counts'))}",
            f"- taint_signals: {compact_taint(rec.get('taint_signals'))}",
            f"- diagnosis: {DIAGNOSES.get(str(r['id']), 'Model false positive on claimed OK row; inspect static proxies.')}",
            "",
        ]
    lines += ["## Top-10 false negatives", ""]
    for rank, idx in enumerate(fn, 1):
        r = cr[idx]
        raw_row = raw[int(r["id"])]
        rec = raw_row["record"]
        lines += [
            f"### FN-{rank} | id {r['id']} | p={p[idx]:.4f} | {r['language']} | {r['repo_id']}",
            f"- test: {rec.get('file_path')} :: {rec.get('test_id')}",
            f"- label={raw_row.get('label')} subtype={raw_row.get('defect_subtype')} verdict={raw_row.get('verdict_reason')} slice={raw_row.get('sampling_slice')}",
            f"- sut_file_path: {rec.get('sut_file_path')}",
            f"- sac_counts: {compact_sac(raw_row.get('sac_counts'))}",
            f"- taint_signals: {compact_taint(rec.get('taint_signals'))}",
            f"- diagnosis: {DIAGNOSES.get(str(r['id']), 'Model false negative on zero-kill/weak-oracle defect; inspect static proxies.')}",
            "",
        ]
    lines += [
        "## Actionable conclusions", "",
        "1. Do not add sac_counts or assert_kill_rate to serving features: they are unavailable before mutation execution and would leak the outcome label.",
        "2. The highest-leverage safe improvement is semantic coverage for weak oracles/mock bypasses (Rust/Python/TS/C#) rather than another static scalar ratio; the GPU Stage A/B path should be run once the deduped pool clears 2,000 positives and C# clears 150.",
        "3. Keep the 26 residual zero-SAC MOCK_BYPASS_DEFECT rows on an adjudication list; do not silently quarantine them without reviewing whether the mock-bypass category is intended as a positive label.",
        "4. Locked hillclimb.py and tests/test_v2.py were not modified.", "",
    ]
    out = Path(args.out)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
