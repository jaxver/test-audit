"""Compare dev_pool Stage B runs against 4M_coderank and v2_43_scalars, and summarize deployment benches."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score as ap

HERE = Path(__file__).resolve().parent
ML = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ML))
import hillclimb  # noqa: E402


def metrics(rows, p, y):
    out = {"n": int(len(y)), "pos": int(np.sum(y)), "pr_auc": float(ap(y, p)) if 0 < y.sum() < len(y) else float("nan"),
           "p_at_r25": hillclimb.precision_at_recall(y, p, 0.25),
           "p_at_r50": hillclimb.precision_at_recall(y, p, 0.50),
           "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y, p),
           "brier": float(np.mean((np.asarray(p, float) - np.asarray(y, int)) ** 2)), "by_language": {}}
    for lang in ("python", "csharp"):
        mask = np.array([r["record"]["language"] == lang for r in rows])
        if mask.any() and y[mask].sum() > 0:
            sub = metrics([rows[i] for i in np.where(mask)[0]], np.asarray(p, float)[mask], y[mask]) if False else None
            out["by_language"][lang] = {
                "n": int(mask.sum()), "pos": int(y[mask].sum()),
                "pr_auc": float(ap(y[mask], p[mask])),
                "p_at_r25": hillclimb.precision_at_recall(y[mask], p[mask], 0.25),
                "p_at_r50": hillclimb.precision_at_recall(y[mask], p[mask], 0.50),
                "wilson_lcb_top10": hillclimb.wilson_precision_top_fraction(y[mask], p[mask]),
                "brier": float(np.mean((np.asarray(p, float)[mask] - y[mask]) ** 2))}
    return out


def main():
    rows_raw = [json.loads(l) for l in open(HERE / "data" / "dev_pool_v2.jsonl")]
    rows = [{"id": str(r["id"]), "record": r["record"], "y": int(r["label"] == "DEFECT")} for r in rows_raw]
    override_ids = {str(json.loads(l)["id"]) for l in open(ML / "label_overrides.jsonl")
                    if json.loads(l).get("changed") and json.loads(l).get("adjudicated") == "OK"}
    for r in rows:
        r["y_adj"] = 0 if r["id"] in override_ids else r["y"]
    by_id = {r["id"]: r for r in rows}
    y_adj = np.array([r["y_adj"] for r in rows], int)
    y_raw = np.array([r["y"] for r in rows], int)
    table = {}
    o = json.load(open(ML / "r2_oof.json"))
    p4 = np.asarray(o["runs"]["4M_coderank"]["xgb"]["p"], float)
    r2_dev = [(i, p) for i, p in zip(o["ids"], p4) if i.startswith("dev:")]
    p4_aligned = np.array([p for i, p in sorted(r2_dev, key=lambda x: int(x[0].split(":")[1]))], float)
    table["4M_coderank (incumbent)"] = metrics(rows, p4_aligned, y_adj)
    fb = json.load(open(HERE / "data" / "dev_pool_feature_bench.json"))
    v2_43 = fb["v2_43_scalars"]
    table["v2_43_scalars"] = {"n": 1420, "pos": 171, "pr_auc": v2_43["pr_auc"], "p_at_r25": v2_43["p_at_r25"],
                              "p_at_r50": v2_43["p_at_r50"], "wilson_lcb_top10": None, "brier": None,
                              "by_language": v2_43.get("by_language", {})}
    for bb in ("gte", "coderank"):
        run = HERE / "runs" / f"dev_{bb}"
        if not (run / "oof.json").exists():
            continue
        oof = json.load(open(run / "oof.json"))
        ids = [str(i) for i in oof["ids"]]
        order = [ids.index(r["id"]) for r in rows]
        p = np.asarray(oof["p"], float)[order]
        table[f"stageB_{bb}_fusion"] = metrics(rows, p, y_adj)
        table[f"stageB_{bb}_fusion"]["raw_pr_auc_172pos"] = float(ap(y_raw, p))
        raw_meta = json.load(open(run / "meta.json"))
        (run / "metrics_summary.json").write_text(json.dumps({
            "labels": "y_adj (1 override id=1294 DEFECT->OK)", "metrics": table[f"stageB_{bb}_fusion"],
            "raw_label_meta_metrics": raw_meta["metrics"],
            "thresholds": raw_meta.get("thresholds"), "gate4": raw_meta.get("gate4"),
            "peak_vram_gb": raw_meta.get("peak_vram_gb"), "fold_seconds": raw_meta.get("fold_seconds")}, indent=1))
    lines = ["# dev_pool v2 comparison (1,420 rows, 171 pos after 1 label override; 4M incumbent 0.2902)", "",
             "| model | PR-AUC | P@R25 | P@R50 | Wilson-LCB@10% | Brier | Py PR-AUC | C# PR-AUC |",
             "|---|---|---|---|---|---|---|---|"]
    def lang_pr(m, lang):
        v = m.get("by_language", {}).get(lang)
        return v.get("pr_auc") if isinstance(v, dict) else v
    for name, m in table.items():
        fmt = lambda v: "-" if v is None else f"{v:.4f}"
        lines.append(f"| {name} | {fmt(m.get('pr_auc'))} | {fmt(m.get('p_at_r25'))} | {fmt(m.get('p_at_r50'))} | "
                     f"{fmt(m.get('wilson_lcb_top10'))} | {fmt(m.get('brier'))} | "
                     f"{fmt(lang_pr(m, 'python'))} | {fmt(lang_pr(m, 'csharp'))} |")
    lines.append("")
    lines.append("Stage B runs trained on dev_pool_v2 with canary_frac=0 (full 1,420-row OOF, 2 epochs). "
                 "meta.json reports raw-label metrics (172 pos: gte PR-AUC 0.2252, coderank 0.2142); table applies "
                 "the single label override for parity with the incumbent. Per-language P@R25/P@R50/Wilson-LCB/Brier "
                 "are saved in runs/dev_{gte,coderank}/metrics_summary.json.")
    lines.append("")
    lines.append("## Deployment variants (CPU, bench_n=4 rich records, host load ~20)")
    lines.append("")
    benches = {}
    for bb in ("gte", "coderank"):
        p = HERE / "runs" / f"dev_{bb}" / "deployment_bench.json"
        if p.exists():
            benches[bb] = json.load(open(p))
    if benches:
        lines.append("| variant | gte latency s/test | gte peak RSS GiB | gte PR-AUC delta | coderank latency | coderank RSS | coderank delta |")
        lines.append("|---|---|---|---|---|---|---|")
        def cell(b, key, sub=None, default="nan"):
            if b is None:
                return "-"
            if key == "fourm":
                if sub == "lat":
                    return f"{b['fourm']['latency_s']:.3f}"
                if sub == "rss":
                    return f"{b['fourm']['peak_rss_gib']:.2f}"
                return "-"
            if key == "full_2048" and sub == "d":
                return "0.0000 (ref)"
            v = b["variants"].get(key, {})
            if sub == "lat":
                return f"{v.get('latency_s', float('nan')):.3f}"
            if sub == "rss":
                return f"{v.get('peak_rss_gib', float('nan')):.2f}"
            return f"{v.get('delta_pr_auc', v.get('delta_pr_auc_fold0', v.get('delta_pr_auc_sample', float('nan')))):.4f}"
        for key, label in (("fourm", "4M_coderank (v1 incumbent)"), ("full_2048", "5-model fp32 2048"),
                           ("single_fp32", "1-model fp32 2048"), ("maxlen1024", "5-model fp32 max_len 1024"),
                           ("int8", "5-model dynamic int8 2048")):
            lines.append(f"| {label} | {cell(benches.get('gte'), key, 'lat')} | {cell(benches.get('gte'), key, 'rss')} | "
                         f"{cell(benches.get('gte'), key, 'd')} | {cell(benches.get('coderank'), key, 'lat')} | "
                         f"{cell(benches.get('coderank'), key, 'rss')} | {cell(benches.get('coderank'), key, 'd')} |")
        lines.append("")
        for bb, b in benches.items():
            d = b["distilled"]
            lines.append(f"- {bb} distilled 4M+v2 student: PR-AUC {d['student_pr_auc']:.4f} (4M {d['fourm_pr_auc']:.4f}, "
                         f"teacher {d['teacher_pr_auc']:.4f}), est latency {d['student_latency_est_s']:.3f}s/test; "
                         f"4M allowed latency {b['allowed_latency_s']:.3f}s/test.")
        lines.append("")
        lines.append("Host load average during these CPU benchmarks was ~20 (shared machine), so absolute latencies "
                     "vary ~2x; ratios within a bench run are more reliable.")
        lines.append("")
        parts = []
        for bb, b in benches.items():
            al = b["allowed_latency_s"]
            ch = b["children"]
            parts.append(
                f"{bb}: 4M {b['fourm']['latency_s']:.3f}s (allowed {al:.3f}s), 5-model {ch['full_fp32']['latency_s']:.3f}s, "
                f"single {ch['single_fp32']['latency_s']:.3f}s, int8 {ch['int8']['latency_s']:.3f}s, "
                f"max_len1024 {ch['maxlen1024']['latency_s']:.3f}s; "
                f"single/5-model/int8 under budget: {ch['single_fp32']['latency_s'] <= al}/"
                f"{ch['full_fp32']['latency_s'] <= al}/{ch['int8']['latency_s'] <= al}")
        lines.append("Recommendation: " + "; ".join(parts) + ". The 5-model fp32 ensemble fails the 1.15x incumbent "
                     "budget by ~3-7x and int8 stays 2-6x over with 10-15 GiB peak RSS; max_len=1024 gives no consistent "
                     "speedup (only -0.005 to -0.008 PR-AUC). The only realistic Gate 4 pass is the distilled 4M+v2 "
                     "single-student (4M pipeline latency + ~2 ms GBDT, ~2.0 GiB, PR-AUC ~0.38 vs 4M 0.29) followed by a "
                     "1-fold cross model if the incumbent measurement is favorable. Deploy the student, not the 5-model "
                     "ensemble; cross-fit/retrain the student on the final v2 pool before release.")
    (HERE / "runs").mkdir(exist_ok=True)
    (HERE / "runs" / "dev_compare.md").write_text("\n".join(lines) + "\n")
    (HERE / "runs" / "dev_compare.json").write_text(json.dumps(table, indent=1))
    print("wrote runs/dev_compare.md")


if __name__ == "__main__":
    main()
