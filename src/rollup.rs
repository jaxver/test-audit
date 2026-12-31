#![warn(clippy::all)]

use crate::dump::DumpRecord;
use crate::model::ModelFinding;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug)]
pub struct RollupConfig {
    pub min_siblings: usize,
    pub min_field_cov: f64,
    pub min_branch_pressure: f64,
}

impl Default for RollupConfig {
    fn default() -> Self {
        Self {
            min_siblings: 2,
            min_field_cov: 0.75,
            min_branch_pressure: 0.50,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SutRollupFinding {
    pub sut_key: String,
    pub sut_file_path: String,
    pub sut_symbol: String,
    pub test_count: usize,
    pub field_cov: f64,
    #[serde(default)]
    pub field_cov_defined: bool,
    pub branch_pressure: f64,
    pub unobserved_fields: Vec<String>,
    pub max_defect_probability: f64,
    pub member_test_ids: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct RollupReport {
    pub retained_findings: Vec<ModelFinding>,
    pub suppressed_count: usize,
    pub sut_findings: Vec<SutRollupFinding>,
}

fn sut_group_key(record: &DumpRecord) -> Option<(String, String)> {
    let path = record.sut_file_path.as_deref()?.trim();
    if path.is_empty() {
        return None;
    }
    let symbol = record.resolved_sut.first()?.symbol.trim();
    if symbol.is_empty() {
        return None;
    }
    let path = path.strip_prefix("./").unwrap_or(path).to_string();
    Some((path, symbol.to_string()))
}

/// Surface-area-normalized suite rollup grouped by normalized SUT symbol ID.
/// Suppresses individual tier=audit findings only when the group has enough
/// siblings, strong joint return-field coverage, and enough branch pressure.
pub fn rollup_by_sut(items: &[(&DumpRecord, &ModelFinding)], cfg: &RollupConfig) -> RollupReport {
    let mut report = RollupReport::default();
    let mut groups: BTreeMap<(String, String), Vec<(&DumpRecord, &ModelFinding)>> = BTreeMap::new();
    for item in items {
        match sut_group_key(item.0) {
            Some(key) => groups.entry(key).or_default().push(*item),
            None => report.retained_findings.push(item.1.clone()),
        }
    }

    for ((path, symbol), members) in groups {
        let sut_key = format!("{}::{}", path, symbol);
        let mut f_ret: BTreeSet<String> = BTreeSet::new();
        let mut union_obs: BTreeSet<String> = BTreeSet::new();
        let mut sum_value_asserts = 0usize;
        let mut sut_branch_count = 0usize;
        let mut max_probability: Option<f64> = None;
        let mut member_test_ids: BTreeSet<String> = BTreeSet::new();
        for (record, finding) in &members {
            let taint = &record.taint_signals;
            f_ret.extend(taint.sut_return_fields.iter().cloned());
            union_obs.extend(taint.observed_return_fields.iter().cloned());
            sum_value_asserts += taint.sut_ret_value_assert_count
                + taint.sut_stateful_observer_assert_count;
            sut_branch_count = sut_branch_count.max(taint.sut_branch_count);
            max_probability = Some(match max_probability {
                Some(cur) => cur.max(finding.defect_probability),
                None => finding.defect_probability,
            });
            member_test_ids.insert(finding.test_id.clone());
        }
        let covered_in_ret = f_ret.intersection(&union_obs).count();
        let field_cov_defined = !f_ret.is_empty();
        let field_cov = if !field_cov_defined {
            0.0
        } else {
            covered_in_ret as f64 / f_ret.len() as f64
        };
        let branch_pressure = (sum_value_asserts as f64 / sut_branch_count.max(1) as f64).min(1.0);
        let unobserved_fields: Vec<String> = f_ret.difference(&union_obs).cloned().collect();
        let has_strong_ok_sibling = members.iter().any(|(rec, f)| {
            f.tier == "ok"
                && (rec.taint_signals.sut_ret_value_assert_count
                    + rec.taint_signals.sut_stateful_observer_assert_count)
                    >= 1
        });
        let coverage_ok = if field_cov_defined {
            field_cov >= cfg.min_field_cov
        } else {
            has_strong_ok_sibling
        };
        let suppress = members.len() >= cfg.min_siblings
            && coverage_ok
            && branch_pressure >= cfg.min_branch_pressure;

        if suppress {
            for (record, finding) in &members {
                let static_rule_hit =
                    !record.static_signals.rules.is_empty() || finding.category == "sut-modified";
                if finding.tier == "audit" && !static_rule_hit {
                    report.suppressed_count += 1;
                } else {
                    report.retained_findings.push((*finding).clone());
                }
            }
        } else {
            for (_, finding) in &members {
                report.retained_findings.push((*finding).clone());
            }
            report.sut_findings.push(SutRollupFinding {
                sut_key,
                sut_file_path: path,
                sut_symbol: symbol,
                test_count: member_test_ids.len(),
                field_cov,
                field_cov_defined,
                branch_pressure,
                unobserved_fields,
                max_defect_probability: max_probability.unwrap_or(0.0),
                member_test_ids: member_test_ids.into_iter().collect(),
            });
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dump::{StaticSignals, SutEntry, TaintSignals};

    #[allow(clippy::too_many_arguments)]
    fn rec(
        id: &str,
        path: Option<&str>,
        sym: Option<&str>,
        sut_fields: &[&str],
        obs_fields: &[&str],
        value_asserts: usize,
        branches: usize,
        rules: &[&str],
    ) -> DumpRecord {
        DumpRecord {
            schema_version: 2,
            extractor_version: "2.2.1".into(),
            repo_id: "r".into(),
            test_id: id.into(),
            test_selector: id.into(),
            language: "rust".into(),
            file_path: "tests/t.rs".into(),
            span: [1, 2],
            test_code_normalized: "assert_eq!(x, 1)".into(),
            inlined_helpers: vec![],
            helper_line_spans: vec![],
            diff_reason: None,
            resolved_sut: sym
                .map(|s| vec![SutEntry {
                    path: path.unwrap_or("src/lib.rs").into(),
                    symbol: s.into(),
                    code: String::new(),
                    line_span: [1, 2],
                }])
                .unwrap_or_default(),
            resolved_sut_callees: vec![],
            module_ids: vec![],
            module_id: String::new(),
            module_resolved: false,
            sut_file_path: path.map(str::to_string),
            sut_line_span: None,
            static_signals: StaticSignals {
                assertions: 1,
                mock_setups: 0,
                mock_verifies: 0,
                cannot_fail: false,
                rules: rules.iter().map(|r| r.to_string()).collect(),
            },
            taint_signals: TaintSignals {
                sut_ret_value_assert_count: value_asserts,
                sut_branch_count: branches,
                sut_return_fields: sut_fields.iter().map(|s| s.to_string()).collect(),
                observed_return_fields: obs_fields.iter().map(|s| s.to_string()).collect(),
                ..TaintSignals::default()
            },
            assertion_sites: Vec::new(),
        }
    }

    fn finding(test_id: &str, tier: &str, probability: f64, category: &str) -> ModelFinding {
        ModelFinding {
            file_path: "tests/t.rs".into(),
            test_id: test_id.into(),
            defect_probability: probability,
            category: category.into(),
            tier: tier.into(),
            reasons: vec![],
        }
    }

    #[test]
    fn suppresses_audits_when_group_has_strong_joint_coverage_and_pressure() {
        let fields = ["total", "tax", "currency", "discount"];
        let a = rec("t1", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &[]);
        let b = rec("t2", Some("src/order.rs"), Some("Order.summary"), &fields, &["currency"], 2, 2, &[]);
        let c = rec("t3", Some("src/order.rs"), Some("Order.summary"), &fields, &["discount"], 1, 2, &[]);
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "audit", 0.7, "model-audit");
        let fc = finding("t3", "audit", 0.8, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb), (&c, &fc)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 3);
        assert!(report.retained_findings.is_empty());
        assert!(report.sut_findings.is_empty());
    }

    #[test]
    fn retains_and_reports_exact_unobserved_fields_when_coverage_low() {
        let fields = ["total", "tax", "currency", "discount"];
        let a = rec("t1", Some("src/order.rs"), Some("Order.summary"), &fields, &["total"], 2, 2, &[]);
        let b = rec("t2", Some("src/order.rs"), Some("Order.summary"), &fields, &["tax"], 2, 2, &[]);
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "audit", 0.7, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 0);
        assert_eq!(report.retained_findings.len(), 2);
        assert_eq!(report.sut_findings.len(), 1);
        let s = &report.sut_findings[0];
        assert_eq!(s.sut_key, "src/order.rs::Order.summary");
        assert_eq!(s.test_count, 2);
        assert_eq!(s.unobserved_fields, vec!["currency", "discount"]);
        assert!((s.field_cov - 0.5).abs() < 1e-9);
        assert!((s.max_defect_probability - 0.7).abs() < 1e-9);
        assert_eq!(s.member_test_ids, vec!["t1", "t2"]);
    }

    #[test]
    fn shallow_siblings_cannot_mask_multi_branch_function() {
        let fields = ["total", "tax"];
        let a = rec("t1", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 1, 12, &[]);
        let b = rec("t2", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 1, 12, &[]);
        let c = rec("t3", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 1, 12, &[]);
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "audit", 0.6, "model-audit");
        let fc = finding("t3", "audit", 0.6, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb), (&c, &fc)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 0);
        assert_eq!(report.retained_findings.len(), 3);
        assert_eq!(report.sut_findings.len(), 1);
        let s = &report.sut_findings[0];
        assert!(s.branch_pressure < 0.50);
        assert!((s.branch_pressure - 0.25).abs() < 1e-9);
        assert_eq!(s.field_cov, 1.0);
    }

    #[test]
    fn block_and_static_rule_hits_are_never_suppressed() {
        let fields = ["total", "tax"];
        let a = rec("t1", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &[]);
        let b = rec("t2", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &[]);
        let c = rec("t3", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &["rule-x"]);
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "block", 0.95, "model-audit");
        let fc = finding("t3", "audit", 0.8, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb), (&c, &fc)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 1);
        let retained: Vec<&str> = report.retained_findings.iter().map(|f| f.test_id.as_str()).collect();
        assert_eq!(retained, vec!["t2", "t3"]);
    }

    #[test]
    fn empty_sut_path_stays_ungrouped_and_unsuppressed() {
        let fields = ["total", "tax"];
        let a = rec("t1", None, None, &fields, &["total", "tax"], 2, 2, &[]);
        let b = rec("t2", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &[]);
        let b2 = rec("t5", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &[]);
        let empty = rec("t3", Some(""), Some("Order.summary"), &fields, &["total", "tax"], 2, 2, &[]);
        let no_sym = rec("t4", Some("src/order.rs"), None, &fields, &["total", "tax"], 2, 2, &[]);
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "audit", 0.6, "model-audit");
        let fb2 = finding("t5", "audit", 0.6, "model-audit");
        let fe = finding("t3", "audit", 0.6, "model-audit");
        let fnm = finding("t4", "audit", 0.6, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb), (&b2, &fb2), (&empty, &fe), (&no_sym, &fnm)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 2);
        let retained: BTreeSet<&str> = report.retained_findings.iter().map(|f| f.test_id.as_str()).collect();
        assert_eq!(retained.into_iter().collect::<Vec<_>>(), vec!["t1", "t3", "t4"]);
    }

    #[test]
    fn unrelated_observed_fields_cannot_push_coverage_above_one() {
        let fields = ["total", "tax", "currency", "discount"];
        let a = rec("t1", Some("src/order.rs"), Some("Order.summary"), &fields, &["total", "bogus"], 2, 2, &[]);
        let b = rec("t2", Some("src/order.rs"), Some("Order.summary"), &fields, &["total"], 2, 2, &[]);
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "audit", 0.6, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 0);
        assert_eq!(report.sut_findings.len(), 1);
        let s = &report.sut_findings[0];
        assert_eq!(s.field_cov, 0.25);
        assert_eq!(s.unobserved_fields, vec!["currency", "discount", "tax"]);
    }
    #[test]
    fn branch_pressure_includes_stateful_observer_asserts() {
        let fields = ["total", "tax"];
        let mut a = rec(
            "t1",
            Some("src/order.rs"),
            Some("Order.summary"),
            &fields,
            &["total", "tax"],
            0,
            2,
            &[],
        );
        a.taint_signals.sut_stateful_observer_assert_count = 2;
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let items = vec![(&a, &fa)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.sut_findings.len(), 1);
        let s = &report.sut_findings[0];
        assert!((s.branch_pressure - 1.0).abs() < 1e-9, "{:?}", s);
    }

    #[test]
    fn empty_sut_return_fields_are_conservative_and_undefined() {
        let a = rec(
            "t1",
            Some("src/order.rs"),
            Some("Order.summary"),
            &[],
            &[],
            2,
            2,
            &[],
        );
        let b = rec(
            "t2",
            Some("src/order.rs"),
            Some("Order.summary"),
            &[],
            &[],
            2,
            2,
            &[],
        );
        let fa = finding("t1", "audit", 0.6, "model-audit");
        let fb = finding("t2", "audit", 0.6, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 0);
        assert_eq!(report.retained_findings.len(), 2);
        let s = &report.sut_findings[0];
        assert_eq!(s.field_cov, 0.0);
        assert!(!s.field_cov_defined);
    }

    #[test]
    fn scalar_sut_with_strong_ok_sibling_suppresses_audits() {
        let a = rec(
            "t1",
            Some("src/check.py"),
            Some("is_valid"),
            &[],
            &[],
            2,
            2,
            &[],
        );
        let b = rec(
            "t2",
            Some("src/check.py"),
            Some("is_valid"),
            &[],
            &[],
            0,
            2,
            &[],
        );
        let fa = finding("t1", "ok", 0.1, "model-ok");
        let fb = finding("t2", "audit", 0.6, "model-audit");
        let items = vec![(&a, &fa), (&b, &fb)];
        let report = rollup_by_sut(&items, &RollupConfig::default());
        assert_eq!(report.suppressed_count, 1);
        assert_eq!(report.retained_findings.len(), 1);
        assert_eq!(report.retained_findings[0].test_id, "t1");
    }

    #[test]
    fn field_cov_defined_defaults_false_for_legacy_json() {
        let legacy = r#"{"sut_key":"src/order.rs::Order.summary","sut_file_path":"src/order.rs","sut_symbol":"Order.summary","test_count":1,"field_cov":1.0,"branch_pressure":1.0,"unobserved_fields":[],"max_defect_probability":0.5,"member_test_ids":["t1"]}"#;
        let parsed: SutRollupFinding = serde_json::from_str(legacy).expect("legacy rollup json");
        assert!(!parsed.field_cov_defined);
        assert_eq!(parsed.field_cov, 1.0);
    }

}
