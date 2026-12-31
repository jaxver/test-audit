#!/usr/bin/env python3
import json
from pathlib import Path
V2 = Path(__file__).resolve().parent
M = V2 / 'v2_pipeline_out/m6'
res = json.load(open(M / 'm6_results.json'))
cons = json.load(open(V2.parent.parent / 'mined_v2/consolidate_summary.json'))
diag = json.load(open(M / 'csharp_diagnosis.json'))
def gate(name):
    s = open(M / name).read(); a = s.find('{\n'); b = s.rfind('\n}')
    return json.loads(s[a:b+2])
g3, g5, gl = gate('gates_direct_d3.log'), gate('gates_direct_d5.log'), gate('gates_lexical.log')
meta3 = json.load(open(M / 'direct_xgb_d3/meta.json'))
meta5 = json.load(open(M / 'direct_xgb/meta.json'))
lexm = json.load(open(M / 'lexical_candidate/metrics.json'))

def row(name, m, gate_obj=None):
    a = m['all']
    g = ''
    if gate_obj:
        g = ('PASS' if gate_obj['pass'] else 'FAIL') + ' ' + ','.join(f"{k.split('_')[0]}={'Y' if v else 'N'}" for k, v in gate_obj['gates'].items())
    ratio = gate_obj['detail']['gate4']['latency_ratio'] if gate_obj else ''
    return (f"| {name} | {a['n']} | {a['pos']} | {a['pr_auc']:.4f} | {a['pr_auc_weighted']:.4f} | {a['p_at_r25']:.4f} | "
            f"{a['wilson_lcb_top10']:.4f} | {a['brier']:.4f} | {ratio if ratio=='' else format(ratio,'.4f')} | {g} |")

L = []
L.append('# Milestone 6 fast CPU/feature hillclimb report')
L.append('')
L.append(f"- Fresh consolidated pool: {cons['pool_rows']} rows / {cons['positives']} positives (climb_cv 3,694 / 1,274 pos; canary_dev 830 untouched)")
L.append('- Raw shards: 5,383 labeled rows / 1,751 pos; unique identities 4,541 / 1,503; after code-dedup + quarantine: 4,524 / 1,495.')
L.append('- Deduped pool by language: ' + ', '.join(f"{k}={v['rows']}/{v['positives']}" for k, v in cons['by_language'].items()))
L.append(f"- Skipped: {cons['skipped_rows']} rows ({cons['skipped_with_assert_kill_rate']} with assert_kill_rate); quarantined: {cons['quarantined_rows']} = {cons['quarantine_by_reason']} by language {cons['quarantine_by_language']}.")
L.append('')
L.append('## Gate 1-4 finalists (incumbent 4M_coderank, bench_n=16)')
L.append('')
L.append('| candidate | n | pos | PR-AUC | weighted PR-AUC | P@R25 | Wilson-LCB@10% | Brier | latency ratio | Gate 1-4 |')
L.append('|---|---|---|---|---|---|---|---|---|---|')
L.append(row('direct_xgb depth3 baseline', res['baseline_direct'], g3))
L.append(row('direct_xgb depth5 promoted', res['focused2']['d5_base'], g5))
L.append(row('lexical TF-IDF stack XGB', res['lexical']['tfidf_stack_xgb'], gl))
L.append('')
L.append('Gate weighted deltas vs 4M: depth3 ' + str({k: round(v,4) for k,v in g3['detail']['delta_by_language'].items()}) +
         '; depth5 ' + str({k: round(v,4) for k,v in g5['detail']['delta_by_language'].items()}) +
         '; lexical ' + str({k: round(v,4) for k,v in gl['detail']['delta_by_language'].items()}) + '.')
L.append('')
L.append('## Per-language PR-AUC (OOF, per-fold Platt)')
L.append('')
L.append('| candidate | Python | C# | TypeScript | Rust |')
L.append('|---|---|---|---|---|')
for name, sm in (('direct_xgb depth3 baseline', res['baseline_direct']), ('direct_xgb depth5 promoted', res['focused2']['d5_base']), ('lexical TF-IDF stack XGB', res['lexical']['tfidf_stack_xgb'])):
    bl = sm['by_language']
    L.append('| ' + name + ' | ' + ' | '.join(f"{bl[l]['pr_auc']:.4f}" for l in ['python','csharp','typescript','rust']) + ' |')
L.append('')
L.append('## C# Gate 3 diagnosis')
L.append('')
L.append('- M5 old snapshot weights: suspicious 0.5928, random_control 3.9521. C# had 91 rows/21 pos; random_control 13 rows/2 pos with weight 51.38 (pos weight 7.90 = 41% of C# positive weight), suspicious 78/19 weight 46.24 (pos weight 11.26).')
L.append('- M5 slice AP: random_control incumbent 0.6000 vs direct 0.1667 (-0.4333), suspicious incumbent 0.3842 vs direct 0.4635 (+0.0793); weighted C# delta -0.0689 while unweighted +0.0517. Two random_control positives: RicoSuter/NJsonSchema (inc 0.0933 vs direct 0.2089) and p-org/P (inc 0.2151 vs direct 0.0591). Brier C# incumbent 0.1794 vs direct 0.1819.')
o = diag['milestone5_old_snapshot']['csharp']; n = diag['milestone6_fresh_direct_d5']['csharp']
L.append(f"- Fresh pool C# 369 rows/81 pos: random_control 50/8 (w_sum {n['slices']['random_control']['w_sum']:.2f}, pos_w {n['slices']['random_control']['pos_w']:.2f}); suspicious 319/73; slice AP delta random_control {n['slices']['random_control']['delta']:+.4f}, suspicious {n['slices']['suspicious']['delta']:+.4f}; unweighted C# delta {n['unweighted_delta']:+.4f}, weighted {n['weighted_delta']:+.4f}; Brier incumbent {n['brier_inc']:.4f} -> direct {n['brier_cand']:.4f}. 4M ranking on the tiny M5 C# random_control slice drove the sign flip, not 4M calibration (Briers nearly equal).")
L.append('')
def tbl(title, d, names=None):
    L.append('## ' + title)
    L.append('')
    L.append('| candidate | PR-AUC | weighted PR-AUC | P@R25 | Wilson | Brier | langs weighted delta |')
    L.append('|---|---|---|---|---|---|---|')
    keys = names if names else list(d.keys())
    for k in keys:
        if k not in d: continue
        a = d[k]['all']
        lw = ' '.join(f"{lang[:2]}={v['delta_pr_auc_weighted']:+.4f}" for lang, v in d[k].get('by_language', {}).items())
        L.append(f"| {k} | {a['pr_auc']:.4f} | {a['pr_auc_weighted']:.4f} | {a['p_at_r25']:.4f} | {a['wilson_lcb_top10']:.4f} | {a['brier']:.4f} | {lw} |")
    L.append('')
tbl('Feature ablation and interactions (direct_xgb depth3 baseline)', res['features'])
tbl('Hyperparameter sweep (selected)', res['sweep'], ['base','depth2','depth4','lambda1','lambda10','colsample02','lr02_n400','mcw5','basefeat_class_bal','basefeat_lang_bal','basefeat_class_lang_bal','basefeat_propensity','basefeat_xgb5_lr5','basefeat_histgb','plus_inter_xgb5_lr5'])
tbl('Focused higher-depth and blend configs', res['focused'])
tbl('Higher-depth follow-up', res['focused2'])
tbl('Lexical TF-IDF stacker', res['lexical'])
L += ['## Decision', '',
      '- Promote direct_xgb with max_depth=5 as default (direct_xgb.py); passes Gate 1-4 at 1.015x 4M latency, PR-AUC 0.7427 vs 0.7288 depth3.',
      '- Lexical TF-IDF stacker passes Gate 1-4 (1.013x) at PR-AUC 0.7414, lower P@R25/Wilson than depth5 and adds vectorizer/stacker bundle complexity: not promoted.',
      '- Feature interactions and class/language reweighting do not improve robustly; best blend d4_inter_xgb7_lr3 gets 0.7453 but adds LR/scaler/interaction complexity and only +0.0026 PR-AUC over depth5: not promoted.',
      '- Pipeline defaults updated: coderank excludes Stage A (--stage-a-backbones gte), direct_xgb enabled, legacy leaky --distill off.']
(M / 'm6_report.md').write_text('\n'.join(L) + '\n')
print('wrote', M / 'm6_report.md')
