#!/usr/bin/env python3
"""Post-run 4-language climb_cv report + Stage A ablation from pipeline run directories."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score as ap
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hillclimb

LANGS = ["python", "csharp", "typescript", "rust"]
RUNS = ["gte", "coderank", "direct_xgb", "distilled", "gte_no_stageA", "coderank_no_stageA"]


def metrics(rows, p, y):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    out = {"n": len(y), "pos": int(y.sum()), "pr_auc": float(ap(y, p)) if 0 < y.sum() < len(y) else float("nan"),
           "p_at_r25": hillclimb.precision_at_recall(y, p, 0.25),
           "p_at_r50": hillclimb.precision_at_recall(y, p, 0.50),
           "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y, p),
           "brier": float(np.mean((p - y) ** 2)), "by_language": {}}
    for lang in LANGS:
        m = np.array([r["language"] == lang for r in rows])
        if m.any() and 0 < y[m].sum() < m.sum():
            out["by_language"][lang] = {
                "n": int(m.sum()), "pos": int(y[m].sum()), "pr_auc": float(ap(y[m], p[m])),
                "p_at_r25": hillclimb.precision_at_recall(y[m], p[m], 0.25),
                "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y[m], p[m]),
                "brier": float(np.mean((p[m] - y[m]) ** 2))}
    return out


def parse_gate(log):
    if not log.exists():
        return {}
    text = log.read_text()
    start, end = text.find("{\n"), text.rfind("\n}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(text[start:end + 2])
    except Exception:
        return {}


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return "nan" if v != v else f"{v:.4f}"
    return str(v)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--out-dir", required=True)
    ap_.add_argument("--pool", required=True)
    ap_.add_argument("--incumbent-score", required=True)
    ap_.add_argument("--report", required=True)
    args = ap_.parse_args()
    out_dir = Path(args.out_dir)
    rows = hillclimb.load_pool(args.pool)
    climb, canary = hillclimb.partition(rows, canary_frac=0.2, seed=0)
    climb_idx = np.where(climb)[0]
    climb_rows = [rows[i] for i in climb_idx]
    by_id = {r["id"]: i for i, r in enumerate(rows)}
    inc_p_all = np.asarray(json.load(open(args.incumbent_score))["p"], float)
    inc_m = metrics(climb_rows, inc_p_all[climb_idx], [r["y"] for r in climb_rows])
    data = {}
    for name in RUNS:
        d = out_dir / name
        if not (d / "oof.json").exists() or not (d / "meta.json").exists():
            continue
        oof = json.load(open(d / "oof.json"))
        meta = json.load(open(d / "meta.json"))
        idx = [by_id[str(i)] for i in oof["ids"]]
        rr = [rows[i] for i in idx]
        m = metrics(rr, oof["p"], oof["y"])
        g = parse_gate(out_dir / f"gates_{name}.log")
        g4 = ((g.get("detail") or {}).get("gate4") or {}) if g else {}
        data[name] = {"meta": meta, "metrics": m, "gate": g, "gate4": g4, "oof": oof}
    L = ["# v2 intermediate 4-language climb_cv report", "",
         f"- pool: {args.pool} rows={len(rows)} climb_cv={len(climb_rows)} canary_dev={int(canary.sum())} (repo-disjoint, untouched)",
         f"- climb positives: {sum(r['y'] for r in climb_rows)} / {len(climb_rows)}",
         f"- incumbent 4M_coderank metrics below use incumbent score {args.incumbent_score} on the same climb_cv rows.", ""]
    L += ["## Overall (climb_cv OOF)", "",
          "| candidate | rows | pos | PR-AUC | P@R25 | P@R50 | Wilson-LCB@10% | Brier | CPU s/test | 4M s/test | latency ratio | Gate 1-4 | delta PR-AUC vs 4M | p (one-sided) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    L.append(f"| incumbent 4M_coderank | {inc_m['n']} | {inc_m['pos']} | {fmt(inc_m['pr_auc'])} | {fmt(inc_m['p_at_r25'])} | "
             f"{fmt(inc_m['p_at_r50'])} | {fmt(inc_m['wilson_lcb_top10'])} | {fmt(inc_m['brier'])} | - | - | - | baseline | - | - |")
    for name in RUNS:
        if name not in data:
            continue
        d = data[name]
        m = d["metrics"]
        g = d["gate"]
        g4 = d["gate4"]
        gate_txt = "not run"
        if g:
            gate_txt = ("PASS" if g.get("pass") else "FAIL") + " " + ",".join(f"{k.split('_')[0]}={'Y' if v else 'N'}" for k, v in (g.get("gates") or {}).items())
        detail = g.get("detail") or {}
        L.append(f"| {name} | {m['n']} | {m['pos']} | {fmt(m['pr_auc'])} | {fmt(m['p_at_r25'])} | {fmt(m['p_at_r50'])} | "
                 f"{fmt(m['wilson_lcb_top10'])} | {fmt(m['brier'])} | {fmt(g4.get('latency_s'))} | {fmt(g4.get('incumbent_latency_s'))} | "
                 f"{fmt(g4.get('latency_ratio'))} | {gate_txt} | {fmt(detail.get('delta_pr_auc'))} | {fmt(detail.get('p_one_sided'))} |")
    L += ["", "## Per-language PR-AUC", "", "| candidate | Python | C# | TypeScript | Rust |", "|---|---|---|---|---|"]
    L.append("| incumbent 4M_coderank | " + " | ".join(fmt((inc_m["by_language"].get(l) or {}).get("pr_auc")) for l in LANGS) + " |")
    for name in RUNS:
        if name in data:
            m = data[name]["metrics"]
            L.append(f"| {name} | " + " | ".join(fmt((m["by_language"].get(l) or {}).get("pr_auc")) for l in LANGS) + " |")
    for key, title in (("p_at_r25", "P@R25"), ("wilson_lcb_top10", "Wilson-LCB@10%"), ("brier", "Brier"), ("pos", "positives")):
        L += ["", f"## Per-language {title}", "", "| candidate | Python | C# | TypeScript | Rust |", "|---|---|---|---|---|"]
        L.append("| incumbent 4M_coderank | " + " | ".join(fmt((inc_m["by_language"].get(l) or {}).get(key)) for l in LANGS) + " |")
        for name in RUNS:
            if name in data:
                m = data[name]["metrics"]
                L.append(f"| {name} | " + " | ".join(fmt((m["by_language"].get(l) or {}).get(key)) for l in LANGS) + " |")
    la_path = out_dir / "leak_audit.json"
    if la_path.exists():
        la = json.load(open(la_path))
        L += ["", "## Leakage audit: teacher distillation vs direct-label baselines (climb_cv OOF)", "",
              "| variant | PR-AUC | P@R25 | Wilson-LCB@10% | Brier | Py PR-AUC | C# PR-AUC | TS PR-AUC | Rust PR-AUC |",
              "|---|---|---|---|---|---|---|---|---|"]
        order = [("incumbent_4m", "incumbent 4M (p_4m only)"), ("teacher_gte", "teacher gte fusion"),
                 ("teacher_coderank", "teacher coderank fusion"),
                 ("leaked_teacher_distilled", "distilled [leaky OOF teacher target]"),
                 ("strict_nested_teacher_distilled", "distilled [strict nested raw margin target]"),
                 ("strict_nested_logit_target", "distilled [strict nested logit target]"),
                 ("direct_p4m_43", "direct-label [logit(p_4m), 43 v2] raw"),
                 ("direct_43", "direct-label [43 v2] raw"), ("direct_p4m_only", "direct-label [p_4m] raw")]
        for key, label in order:
            mm = la.get(key)
            if not isinstance(mm, dict):
                continue
            bl = mm.get("by_language") or {}
            L.append(f"| {label} | {fmt(mm.get('pr_auc'))} | {fmt(mm.get('p_at_r25'))} | {fmt(mm.get('wilson_lcb_top10'))} | "
                     f"{fmt(mm.get('brier'))} | " + " | ".join(fmt((bl.get(l) or {}).get("pr_auc")) for l in LANGS) + " |")
        imps = la.get("feature_importances") or {}
        if imps:
            top = sorted(imps.items(), key=lambda kv: -kv[1])[:12]
            taint = sorted([(k, v) for k, v in imps.items() if k.startswith("taint_")], key=lambda kv: -kv[1])[:5]
            L += ["", "Feature importances (direct-label [p_4m,43] full-climb XGBClassifier): "
                  f"logit_p4m={fmt(imps.get('logit_p4m'))}; top: " + ", ".join(f"{k}={v:.4f}" for k, v in top) +
                  "; top taint: " + ", ".join(f"{k}={v:.4f}" for k, v in taint) + "."]
        L += ["", "Note: leak_audit direct_* PR-AUC uses a single global Platt on raw OOF scores; the deployed "
              "direct_xgb candidate uses per-fold Platt calibration (same calibration scheme as teachers), reported in the overall table above."]
    L += ["", "## Stage A ablation (with vs without skipped-pool pre-finetuning)", "",
          "| backbone | PR-AUC with | PR-AUC without | delta | P@R25 delta | Wilson delta | Brier delta | Gate with | Gate without |",
          "|---|---|---|---|---|---|---|---|---|"]
    for bb in ("gte", "coderank"):
        if bb in data and f"{bb}_no_stageA" in data:
            a, b = data[bb]["metrics"], data[f"{bb}_no_stageA"]["metrics"]
            ga = "PASS" if (data[bb]["gate"] or {}).get("pass") else "FAIL"
            gb = "PASS" if (data[f"{bb}_no_stageA"]["gate"] or {}).get("pass") else "FAIL"
            L.append(f"| {bb} | {fmt(a['pr_auc'])} | {fmt(b['pr_auc'])} | {fmt(a['pr_auc'] - b['pr_auc'])} | "
                     f"{fmt(a['p_at_r25'] - b['p_at_r25'])} | {fmt(a['wilson_lcb_top10'] - b['wilson_lcb_top10'])} | "
                     f"{fmt(a['brier'] - b['brier'])} | {ga} | {gb} |")
    L += ["", "### Ablation per-language PR-AUC", "", "| backbone | Python delta | C# delta | TypeScript delta | Rust delta |", "|---|---|---|---|---|"]
    for bb in ("gte", "coderank"):
        if bb in data and f"{bb}_no_stageA" in data:
            a, b = data[bb]["metrics"], data[f"{bb}_no_stageA"]["metrics"]
            L.append(f"| {bb} | " + " | ".join(fmt(((a["by_language"].get(l) or {}).get("pr_auc") or float("nan")) - ((b["by_language"].get(l) or {}).get("pr_auc") or float("nan"))) for l in LANGS) + " |")
    Path(args.report).write_text("\n".join(L) + "\n")
    print("wrote", args.report)


if __name__ == "__main__":
    main()
